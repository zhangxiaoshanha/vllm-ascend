# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare, run and compare fixed 43k/380 W8A8 PD experiments. See benchmarks/README.md."""

import argparse
import hashlib
import json
import math
import statistics
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from prometheus_client.parser import text_string_to_metric_families
from tokenizers import Tokenizer

PROMPT = 43_000
OUTPUT = 380
PREFIX = 8192
METRICS = (
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_kv_computed_tokens_sum",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    # A failed run never replaces a usable comparison input.
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False)
        stream.write("\n")


def token_ids(value):
    return isinstance(value, list) and all(type(token) is int and token >= 0 for token in value)


def prepare(client, sources, model, tokenizer_file=None, tokenize_url=None):
    tokenizer = Tokenizer.from_file(str(tokenizer_file)) if tokenizer_file else None
    prompts = []
    for path in sources:
        text = path.read_text(encoding="utf-8")
        if tokenizer is None:
            response = client.post(tokenize_url, json={"model": model, "prompt": text, "add_special_tokens": False})
            response.raise_for_status()
            ids = response.json()["tokens"][:PROMPT]
        else:
            ids = tokenizer.encode(text, add_special_tokens=False).ids[:PROMPT]
        if not token_ids(ids) or len(ids) != PROMPT:
            raise ValueError(f"{path} needs at least {PROMPT} model tokens")
        prompts.append(ids)
    if len({digest(ids) for ids in prompts}) != len(prompts):
        raise ValueError("Duplicate 43k input after tokenization")
    return {
        "model": model,
        "prompts": prompts,
        "tokenizer_sha256": hashlib.sha256(tokenizer_file.read_bytes()).hexdigest() if tokenizer_file else None,
    }


def check_setup(setup):
    for key in ("checkpoint", "tokenizer_revision", "vllm_revision", "cann", "torch_npu", "launch_config"):
        if not setup.get(key):
            raise ValueError(f"Missing deployment field {key}")
    if (setup.get("hardware"), setup.get("quantization")) != ("A3", "W8A8"):
        raise ValueError("This experiment requires the A3 W8A8 deployment manifest")
    for key in ("prefill_dp", "prefill_tp", "decode_dp", "decode_tp", "prefill_npus"):
        if type(setup.get(key)) is not int or setup[key] < 1:
            raise ValueError(f"Invalid deployment field {key}")


def complete(client, url, model, ids, output, salt, *, audit=False):
    body = {
        "model": model,
        "prompt": ids,
        "max_tokens": output,
        "temperature": 0,
        "seed": 41,
        "ignore_eos": True,
        "add_special_tokens": False,
        "cache_salt": salt,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": audit,
    }
    generated = []
    text_parts = []
    first = last = usage = reason = None
    done = False
    saw_prompt_ids = False
    started = time.perf_counter()
    request_id = f"dsv41-{salt}-{len(ids)}"
    with client.stream("POST", url, json=body, headers={"X-Session-Id": salt, "X-Request-Id": request_id}) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            frame = json.loads(data)
            if "error" in frame:
                raise ValueError(f"Completion failed: {frame['error']}")
            if frame.get("usage") is not None:
                usage = frame["usage"]
            for choice in frame["choices"]:
                if choice["index"] != 0 or choice.get("stop_reason") == "recomputed":
                    raise ValueError("Unexpected choice or PD recomputation")
                if choice.get("prompt_token_ids") is not None:
                    if choice["prompt_token_ids"] != ids:
                        raise ValueError("Server received different prompt IDs")
                    saw_prompt_ids = True
                delta = choice.get("token_ids") or []
                if audit and not token_ids(delta):
                    raise ValueError("Invalid generated token IDs")
                generated.extend(delta)
                text = choice.get("text") or ""
                text_parts.append(text)
                if delta or text:
                    last = time.perf_counter()
                    if first is None:
                        first = last
                if choice.get("finish_reason"):
                    reason = choice["finish_reason"]
    elapsed = time.perf_counter() - started
    if not (done and first is not None and reason == "length" and usage):
        raise ValueError("Incomplete completion stream or unexpected finish reason")
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (len(ids), output):
        raise ValueError(f"Unexpected server token counts: {usage}")
    if audit and len(generated) != output:
        raise ValueError("Server did not return all generated token IDs")
    if audit and not saw_prompt_ids:
        raise ValueError("Server did not confirm the input token IDs")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if type(cached) is not int or not 0 <= cached <= len(ids):
        raise ValueError("Missing valid P-side cached_tokens; enable prompt token details on the prefiller")
    return {
        "request_id": request_id,
        "cached": cached,
        "ttft_ms": (first - started) * 1000,
        "tpot_ms": (last - first) * 1000 / max(output - 1, 1),
        "e2e_ms": elapsed * 1000,
        "text_hash": digest("".join(text_parts)),
        "ids": generated,
    }


def snapshot(client, urls, model):
    counters = {}
    for url in urls:
        response = client.get(url)
        response.raise_for_status()
        for family in text_string_to_metric_families(response.text):
            for sample in family.samples:
                if sample.name in METRICS and sample.labels.get("model_name") == model:
                    key = (url, tuple(sorted(sample.labels.items())), sample.name)
                    counters[key] = sample.value
        if {key[2] for key in counters if key[0] == url} != set(METRICS):
            raise ValueError(f"Missing prefiller metrics for model {model} at {url}")
    return counters


def await_metrics(client, urls, model, before, count):
    deadline = time.monotonic() + 30
    while True:
        after = snapshot(client, urls, model)
        if after.keys() != before.keys() or any(after[k] < before[k] for k in before):
            raise ValueError("P metric series changed or counters reset")
        changes = [sum(after[k] - before[k] for k in before if k[2] == name) for name in METRICS]
        if changes[0] == count:
            return after, changes
        if changes[0] > count or time.monotonic() >= deadline:
            raise ValueError(f"Expected {count} completed P requests, observed {changes[0]}")
        time.sleep(0.25)


def run_phase(client, fixture, args, *, audit):
    prompts, model = fixture["prompts"], fixture["model"]
    urls = args.prefill_metrics
    url = args.base_url.rstrip("/") + "/v1/completions"
    salts = [uuid.uuid4().hex for _ in prompts]
    before = snapshot(client, urls, model)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:

        def warm(ids, salt):
            return complete(client, url, model, ids[:PREFIX], 1, salt, audit=True)

        def send(ids, salt):
            return complete(client, url, model, ids, OUTPUT, salt, audit=audit)

        if args.cache == "prefix":
            list(pool.map(warm, prompts, salts))
            before, _ = await_metrics(client, urls, model, before, len(prompts))
        start = time.perf_counter()
        rows = list(pool.map(send, prompts, salts))
        elapsed = time.perf_counter() - start
    _, (_, prefill_seconds, computed) = await_metrics(client, urls, model, before, len(rows))
    for row in rows:
        if args.cache == "cold" and row["cached"] != 0:
            raise ValueError("Unexpected prefix hit in cold run")
        if args.cache == "prefix" and not 0 < row["cached"] <= PREFIX:
            raise ValueError("Expected a verified partial P prefix hit")
    if computed != sum(PROMPT - row["cached"] for row in rows):
        raise ValueError("P computed-token counter disagrees with proxy cache usage")
    return rows, {"seconds": elapsed, "p_computed_tokens": computed, "p_prefill_seconds_sum": prefill_seconds}


def run(client, fixture, setup, args):
    check_setup(setup)
    prompts = fixture["prompts"]
    if not prompts or any(not token_ids(p) or len(p) != PROMPT for p in prompts):
        raise ValueError("Invalid 43k token fixture")
    if not 1 <= args.concurrency <= len(prompts):
        raise ValueError("Concurrency must be between one and the number of prompts")
    if len(set(args.prefill_metrics)) != len(args.prefill_metrics):
        raise ValueError("Duplicate prefiller metrics URL")
    measured, window = run_phase(client, fixture, args, audit=False)
    checked, _ = run_phase(client, fixture, args, audit=True)
    for index, (timed, audited) in enumerate(zip(measured, checked, strict=True)):
        if (timed["text_hash"], timed["cached"]) != (audited["text_hash"], audited["cached"]):
            raise ValueError(f"Timed and token-audit runs differ on prompt {index}")
        timed["ids"] = audited["ids"]
    metrics = {
        "p_computed_tokens_per_s_per_npu_pd_window": window["p_computed_tokens"]
        / window["seconds"]
        / setup["prefill_npus"],
        "p_mean_prefill_ms": 1000 * window["p_prefill_seconds_sum"] / len(measured),
        "requests_per_s": len(measured) / window["seconds"],
    }
    for field in ("ttft_ms", "tpot_ms", "e2e_ms"):
        values = sorted(row[field] for row in measured)
        metrics[field + "_p50"] = statistics.median(values)
        metrics[field + "_p95"] = values[math.ceil(0.95 * len(values)) - 1]
    return {
        "revision": args.revision,
        "fixture": digest(fixture),
        "setup": setup,
        "cache": args.cache,
        "concurrency": args.concurrency,
        "rows": measured,
        "window": window,
        "metrics": metrics,
    }


def compare(base, candidate, scope):
    for key in ("fixture", "concurrency", "cache"):
        if base[key] != candidate[key]:
            raise ValueError(f"Incompatible runs: {key}")
    changed = {
        k for k in base["setup"].keys() | candidate["setup"].keys() if base["setup"].get(k) != candidate["setup"].get(k)
    }
    if changed - ({"vllm_revision"} if scope == "series" else set()):
        raise ValueError(f"Incompatible deployments: {sorted(changed)}")
    for i, (left, right) in enumerate(zip(base["rows"], candidate["rows"], strict=True)):
        if left["cached"] != right["cached"]:
            raise ValueError(f"Prompt {i}: P cache hit lengths differ")
        if len(left["ids"]) != OUTPUT or len(right["ids"]) != OUTPUT:
            raise ValueError(f"Prompt {i}: missing generated IDs")
        for position, (a, b) in enumerate(zip(left["ids"], right["ids"])):
            if a != b:
                raise ValueError(f"Prompt {i}, output token {position}: baseline {a}, candidate {b}")
        if left["text_hash"] != right["text_hash"]:
            raise ValueError(f"Prompt {i}: streamed text differs for identical output IDs")
    delta = {}
    for name, a in base["metrics"].items():
        b = candidate["metrics"][name]
        delta[name] = {"baseline": a, "candidate": b, "change_pct": (b / a - 1) * 100 if a else None}
    return {
        "scope": scope,
        "baseline": base["revision"],
        "candidate": candidate["revision"],
        "compared_tokens": OUTPUT * len(base["rows"]),
        "metrics": delta,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Freeze token IDs using the serving tokenizer")
    tokenization = prep.add_mutually_exclusive_group(required=True)
    tokenization.add_argument("--tokenize-url", help="Direct P engine /tokenize URL")
    tokenization.add_argument("--tokenizer-file", type=Path, help="Local checkpoint tokenizer.json for raw text")
    prep.add_argument("--model", required=True, help="Served model name")
    prep.add_argument("--output", type=Path, required=True)
    prep.add_argument("texts", type=Path, nargs="+", help="One UTF-8 long prompt per file")
    bench = commands.add_parser("run", help="Measure and audit one deployment")
    bench.add_argument("--fixture", type=Path, required=True)
    bench.add_argument("--setup", type=Path, required=True)
    bench.add_argument("--revision", required=True, help="Ascend commit and optional optimization setting")
    bench.add_argument("--base-url", required=True, help="PD proxy URL without /v1")
    bench.add_argument("--prefill-metrics", nargs="+", required=True, help="Non-overlapping P /metrics URLs")
    bench.add_argument("--cache", choices=("cold", "prefix"), default="cold")
    bench.add_argument("--concurrency", type=int, default=1)
    bench.add_argument("--output", type=Path, required=True)
    diff = commands.add_parser("compare", help="Verify every output ID and report paired performance metrics")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--scope", choices=("pr", "series"), default="pr")
    args = parser.parse_args()
    if args.command == "compare":
        print(json.dumps(compare(read_json(args.baseline), read_json(args.candidate), args.scope), indent=2))
        return
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    with httpx.Client(timeout=600) as client:
        if args.command == "prepare":
            result = prepare(client, args.texts, args.model, args.tokenizer_file, args.tokenize_url)
        else:
            result = run(client, read_json(args.fixture), read_json(args.setup), args)
    save(args.output, result)


if __name__ == "__main__":
    main()
