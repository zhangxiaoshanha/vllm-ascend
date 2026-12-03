# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

SPEC = importlib.util.spec_from_file_location("pd_bench", Path(__file__).resolve().parents[1] / "dsv41_w8a8_pd.py")
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

SETUP = {
    "hardware": "A3",
    "quantization": "W8A8",
    "checkpoint": "test",
    "tokenizer_revision": "test",
    "vllm_revision": "test",
    "cann": "test",
    "torch_npu": "test",
    "launch_config": "test",
    "prefill_dp": 4,
    "prefill_tp": 4,
    "decode_dp": 8,
    "decode_tp": 2,
    "prefill_npus": 16,
}


class ReplayServer:
    def __init__(self):
        self.count = 0
        self.computed = 0
        self.warmed = set()
        self.bodies = []
        self.damage = None

    def __call__(self, req):
        if req.url.path == "/metrics":
            values = (self.count, self.count * 0.02, self.computed)
            lines = [f'{name}{{model_name="dsv41",engine="0"}} {value}' for name, value in zip(bench.METRICS, values)]
            return httpx.Response(200, text="\n".join(lines))
        body = json.loads(req.content)
        if req.url.path == "/tokenize":
            assert body["add_special_tokens"] is False
            return httpx.Response(200, json={"tokens": [1] * len(body["prompt"])})
        assert req.url.path == "/v1/completions"
        assert body["ignore_eos"] and body["stream_options"]["include_usage"]
        assert body["temperature"] == 0 and req.headers["X-Session-Id"] == body["cache_salt"]
        assert req.headers["X-Request-Id"]
        n, output = len(body["prompt"]), body["max_tokens"]
        cached = bench.PREFIX if body["cache_salt"] in self.warmed else 0
        if n == bench.PREFIX:
            self.warmed.add(body["cache_salt"])
        self.bodies.append((n, body["return_token_ids"]))
        self.count += 1
        self.computed += n - cached + (1 if self.damage == "counters" else 0)
        usage = {"prompt_tokens": n, "completion_tokens": output, "prompt_tokens_details": {"cached_tokens": cached}}
        if self.damage == "length":
            usage["completion_tokens"] -= 1
        tokens = [body["prompt"][0]] * output
        if self.damage == "missing token":
            tokens.pop()
        choices = [{"index": 0, "text": "answer", "finish_reason": "length"}]
        if body["return_token_ids"]:
            choices[0].update(token_ids=tokens, prompt_token_ids=body["prompt"])
        frames = [json.dumps({"choices": choices}), json.dumps({"choices": [], "usage": usage})]
        if self.damage != "truncated":
            frames.append("[DONE]")
        return httpx.Response(200, text="".join(f"data: {frame}\n\n" for frame in frames))


def measure(cache="cold", damage=None):
    server = ReplayServer()
    server.damage = damage
    args = SimpleNamespace(
        cache=cache, concurrency=1, prefill_metrics=["http://p/metrics"], base_url="http://pd", revision="baseline"
    )
    with httpx.Client(transport=httpx.MockTransport(server)) as client:
        result = bench.run(client, {"prompts": [[1] * bench.PROMPT], "model": "dsv41"}, SETUP.copy(), args)
    return result, server


def test_prepare_uses_real_text_and_freezes_local_tokenizer(tmp_path):
    tokenizer = Tokenizer(models.WordLevel({"word": 0, "[UNK]": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_file))
    source = tmp_path / "prompt.txt"
    source.write_text("word " * (bench.PROMPT + 1), encoding="utf-8")
    fixture = bench.prepare(None, [source], "dsv41", tokenizer_file)
    assert fixture["prompts"] == [[0] * bench.PROMPT]
    assert len(fixture["tokenizer_sha256"]) == 64
    with pytest.raises(ValueError, match="Duplicate"):
        bench.prepare(None, [source, source], "dsv41", tokenizer_file)
    source.write_text("word", encoding="utf-8")
    with pytest.raises(ValueError, match="at least"):
        bench.prepare(None, [source], "dsv41", tokenizer_file)


def test_serving_tokenizer(tmp_path):
    source = tmp_path / "long.txt"
    source.write_text("a" * (bench.PROMPT + 2))
    with httpx.Client(transport=httpx.MockTransport(ReplayServer())) as client:
        fixture = bench.prepare(client, [source], "dsv41", tokenize_url="http://p/tokenize")
    assert fixture["prompts"] == [[1] * bench.PROMPT]


@pytest.mark.parametrize("cache,expected", [("cold", 0), ("prefix", bench.PREFIX)])
def test_run_and_compare(cache, expected):
    result, server = measure(cache)
    row = result["rows"][0]
    assert row["cached"] == expected and len(row["ids"]) == bench.OUTPUT
    assert [audit for size, audit in server.bodies if size == bench.PROMPT] == [False, True]
    assert result["window"]["p_computed_tokens"] == bench.PROMPT - expected
    assert result["metrics"]["p_mean_prefill_ms"] == pytest.approx(20)
    assert bench.compare(result, result, "pr")["compared_tokens"] == bench.OUTPUT


@pytest.mark.parametrize(
    "damage,message",
    [
        ("length", "token counts"),
        ("truncated", "Incomplete"),
        ("missing token", "all generated"),
        ("counters", "computed-token"),
    ],
)
def test_reject_incomplete_measurement(damage, message):
    with pytest.raises(ValueError, match=message):
        measure(damage=damage)


def test_comparison_identifies_first_different_token_and_deployment():
    base, _ = measure()
    other = copy.deepcopy(base)
    other["setup"]["vllm_revision"] = "next"
    with pytest.raises(ValueError, match="vllm_revision"):
        bench.compare(base, other, "pr")
    bench.compare(base, other, "series")
    other["rows"][0]["ids"][18] += 1
    with pytest.raises(ValueError, match="output token 18"):
        bench.compare(base, other, "series")
    other["setup"]["prefill_tp"] = 1
    with pytest.raises(ValueError, match="prefill_tp"):
        bench.compare(base, other, "series")


def test_cli_writes_replayable_results(tmp_path, monkeypatch, capsys):
    server = ReplayServer()
    client_type = httpx.Client
    monkeypatch.setattr(bench.httpx, "Client", lambda **kw: client_type(transport=httpx.MockTransport(server), **kw))

    def invoke(*args):
        monkeypatch.setattr(sys, "argv", ["dsv41_w8a8_pd.py", *map(str, args)])
        bench.main()

    fixture, setup = tmp_path / "requests.json", tmp_path / "setup.json"
    source = tmp_path / "text"
    source.write_text("w" * bench.PROMPT)
    invoke("prepare", "--tokenize-url", "http://p/tokenize", "--model", "dsv41", "--output", fixture, source)
    setup.write_text(json.dumps(SETUP))
    for label in ("base", "candidate"):
        invoke(
            "run",
            "--fixture",
            fixture,
            "--setup",
            setup,
            "--base-url",
            "http://pd",
            "--prefill-metrics",
            "http://p/metrics",
            "--revision",
            label,
            "--output",
            tmp_path / label,
        )
    invoke("compare", tmp_path / "base", tmp_path / "candidate")
    assert json.loads(capsys.readouterr().out)["compared_tokens"] == bench.OUTPUT


def test_concurrent_inputs_keep_request_order_and_unique_cache_namespaces():
    fixture = {"prompts": [[token] * bench.PROMPT for token in (5, 6)], "model": "dsv41"}
    args = SimpleNamespace(
        cache="prefix", concurrency=2, prefill_metrics=["http://p/metrics"], base_url="http://pd", revision="concurrent"
    )
    with httpx.Client(transport=httpx.MockTransport(ReplayServer())) as client:
        result = bench.run(client, fixture, SETUP, args)
    assert len({row["request_id"] for row in result["rows"]}) == 2
    assert [row["ids"][0] for row in result["rows"]] == [5, 6]
    assert result["window"]["p_computed_tokens"] == 2 * (bench.PROMPT - bench.PREFIX)
