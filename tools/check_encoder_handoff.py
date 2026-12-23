# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Check an isolated Flash handoff smoke run or KEEP pressure round from P and D INFO logs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

STAGES = {
    "P.capture": (),
    "P.issue": ("issued",),
    "D.ticket": ("received",),
    "D.dispatch": ("parsed", "attached"),
    "D.reserve": ("accepted",),
    "D.read": ("valid",),
    "D.ready": ("published",),
    "D.resumed": (),
}


def terminal_error(events):
    if "D.finish" in events and events["D.finish"].get("status") not in ("FINISHED_STOPPED", "FINISHED_LENGTH_CAPPED"):
        return "abnormal D terminal status"
    if events.get("Proxy.return", {}).get("error") or "Proxy.error" in events:
        return "failed proxy response"
    if events.get("D.finish", {}).get("deferred") or "D.drain" in events:
        return "D request terminated during a pending READ"
    return None


def outcome(events):
    if error := terminal_error(events):
        return error
    for name in ("P.skip", "D.fallback"):
        if name in events:
            return f"{name} {events[name]['reason']}"
    for name, fields in STAGES.items():
        if name not in events:
            return f"missing {name}"
        for field in fields:
            if events[name].get(field) is not True:
                return f"{name} {field} failed"
    rows = events["D.resumed"]["rows"]
    if rows <= 0 or rows != events["P.issue"]["rows"]:
        return "replay row mismatch"
    return "resumed"


def read_events(paths):
    requests = defaultdict(dict)
    decoder = json.JSONDecoder()
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as log:
            for number, line in enumerate(log, 1):
                if "P8TRACE " not in line:
                    continue
                if line.count("P8TRACE ") != 1:
                    raise ValueError(f"{path}:{number} interleaved trace records")
                event, _ = decoder.raw_decode(line.split("P8TRACE ", 1)[1].lstrip())
                stages = requests[event["ref"]]
                if event["stage"] in stages:
                    raise ValueError(f"{path}:{number} duplicate {event['stage']} for {event['ref']}")
                stages[event["stage"]] = event
    return requests


def check(paths, expected):
    requests = read_events(paths)
    counts = Counter()
    for ref, events in requests.items():
        result = outcome(events)
        counts[result] += 1
        if result != "resumed":
            print(ref, result)
    ok = expected > 0 and len(requests) == counts["resumed"] == expected
    print("PASS" if ok else "INCOMPLETE", f"expected={expected} observed={len(requests)}", dict(counts))
    return ok


def timing(values):
    if not values:
        return {"n": 0}
    values = sorted(values)
    n = len(values)
    return {"n": n, "p50_ms": values[(n - 1) // 2], "p90_ms": values[(9 * n - 1) // 10], "max_ms": values[-1]}


def route(events, issued):
    """Classify one completed KEEP request. Missing evidence never implies a cache hit."""
    if error := terminal_error(events):
        raise ValueError(error)
    if "D.no_read" in events:
        event = events["D.no_read"]
        if any(name.startswith("D.") and name not in ("D.no_read", "D.finish") for name in events):
            raise ValueError("conflicting D.no_read and transfer")
        if event["received"] is not issued or event["external"] != 0:
            raise ValueError("inconsistent D.no_read")
        return "no_read_issued" if issued else "no_read_not_issued"
    dispatch = events["D.dispatch"]
    if (
        events["D.ticket"]["received"] is not issued
        or type(dispatch["external"]) is not int
        or dispatch["external"] <= 0
    ):
        raise ValueError("ticket mismatch or invalid dispatch")
    if issued:
        result = outcome(events)
        if (
            result != "resumed"
            or events["D.ready"]["failed"] is not False
            or events["D.ready"]["cancelled"] is not False
        ):
            raise ValueError(f"incomplete recovery ({result})")
        return "resumed"
    if (
        dispatch["parsed"] is not False
        or dispatch["attached"] is not False
        or any(name.startswith("D.") and name not in ("D.ticket", "D.dispatch", "D.finish") for name in events)
    ):
        raise ValueError("unexpected encoder activity without ticket")
    return "global_kv_only"


def check_round(paths, expected, tickets, external, wait_ms, *, joint=False, observe=False):
    """Check isolated, drained KEEP rounds, including P capacity fallback and zero-read D requests."""
    requests = read_events(paths)
    counts = Counter()
    per_rank = defaultdict(Counter)
    waits, holds, issues = [], [], []
    queue_ms, occupied, reads, validations, p_credits, d_credits = [], [], [], [], [], []
    by_decoder = defaultdict(Counter)
    for ref, events in requests.items():
        try:
            issue = events["P.issue"]
            issued = issue["issued"]
            rank = per_rank[issue["dp"]]
            if type(issued) is not bool or issued != ("P.capture" in events) or issue["budget_ms"] != wait_ms:
                raise ValueError("capture, issue or admission configuration mismatch")
            counts["issued"] += int(issued)
            rank["requests"] += 1
            admission = events.get("P.admit")
            if issue.get("joint", False) is not joint:
                raise ValueError("wrong coordinator configuration")
            if (joint or wait_ms) and issue["length"] > 256 and not admission:
                raise ValueError("missing per-request P.admit")
            if admission is not None:
                if not (wait_ms or joint) or type(admission["reserved"]) is not bool or admission["dp"] != issue["dp"]:
                    raise ValueError("invalid early admission")
                if admission.get("waited", admission["waited_ms"] > 0) != ("P.wait" in events):
                    raise ValueError("incomplete wait evidence")
                if joint and (
                    not admission["joint"] or "P.wait" in events or (not observe and not admission["reserved"])
                ):
                    raise ValueError("joint admission did not reserve P immediately")
                counts["reserved" if admission["reserved"] else "unreserved"] += 1
                if (
                    not admission["reserved"]
                    and not observe
                    and ("P.wait" not in events or admission["waited_ms"] < wait_ms)
                ):
                    raise ValueError("unreserved admission before wait budget expired")
            if "P.wait" in events:
                if not admission or events["P.wait"]["budget_ms"] != wait_ms:
                    raise ValueError("missing admission after wait or wrong budget")
                waits.append(admission["waited_ms"])
            if issued:
                if "P.skip" in events or events["P.capture"]["length"] != issue["length"]:
                    raise ValueError("invalid capture or conflicting skip")
                release = events["P.release"]
                elapsed = release["mono_ns"] - issue["mono_ns"]
                if release["reason"] != "finished_sending" or release["dp"] != issue["dp"] or elapsed < 0:
                    raise ValueError("invalid P release")
                holds.append(round(elapsed / 1e6, 3))
            else:
                reason = events["P.skip"]["reason"] if "P.skip" in events else "short"
                if reason not in ("capacity", "prefix") and (reason != "short" or issue["length"] > 256):
                    raise ValueError("unexplained missing ticket")
                if admission and admission["reserved"] and (reason != "prefix" or "P.release" not in events):
                    raise ValueError("unreleased reservation or reserved request skipped for capacity")
                counts[reason] += 1
                rank[reason] += 1
            result = route(events, issued)
            decoder = events.get("D.no_read") or events["D.dispatch"]
            if joint:
                admit, returned = events["Proxy.admit"], events["Proxy.return"]
                for event in (admit, returned):
                    if (event["p"], event["d"]) != (issue["dp"], decoder["dp"]):
                        raise ValueError("unexpected DP assignment")
                if admit["ticket"] is not issued or events["D.finish"]["dp"] != decoder["dp"]:
                    raise ValueError("ticket mismatch or incorrect D rank")
                p_reason, p_ms = returned["releases"]["P"]
                d_reason, d_ms = returned["releases"]["D"]
                if p_reason != ("finished_sending" if issued else "no_ticket") or d_reason != "finished":
                    raise ValueError("abnormal credit return")
                queue_ms.append(admit["queue_ms"])
                p_credits.append(p_ms)
                d_credits.append(d_ms)
                if admission and admission["reserved"]:
                    release = events["P.release"]
                    if (
                        admission["slot"] != release["slot"]
                        or release["mono_ns"] < admission["mono_ns"]
                        or release["dp"] != issue["dp"]
                    ):
                        raise ValueError("P slot ownership mismatch")
                    occupied.append((release["mono_ns"] - admission["mono_ns"]) / 1e6)
                if result == "resumed":
                    slot = events["D.reserve"]["slot"]
                    if events["D.read"]["source"] != events["P.release"]["slot"] or any(
                        events["D." + stage]["slot"] != slot for stage in ("read", "restore", "resumed", "retire")
                    ):
                        raise ValueError("D slot ownership mismatch")
                    reads.append(events["D.read"]["read_ms"])
                    validations.append(events["D.read"]["validate_ms"])
            by_decoder[decoder["dp"]][result] += 1
            counts[result] += 1
            rank[result] += 1
            if "D.dispatch" in events:
                counts["external"] += events["D.dispatch"]["external"]
        except (KeyError, TypeError, ValueError) as exc:
            issues.append(f"{ref} {exc}")
    if expected <= 0 or (len(requests), counts["issued"], counts["external"]) != (expected, tickets, external):
        issues.append("trace totals disagree with proxy or D metrics")
    if wait_ms and not (counts["reserved"] + counts["unreserved"]):
        issues.append("no early admissions observed")
    dispatches = counts["resumed"] + counts["global_kv_only"]
    report = dict(
        requests=len(requests),
        counts=counts,
        by_producer_dp=per_rank,
        by_consumer_dp=by_decoder,
        wait=timing(waits),
        issue_to_release=timing(holds),
        queue=timing(queue_ms),
        admission_to_release=timing(occupied),
        p_credit=timing(p_credits),
        d_credit=timing(d_credits),
        read=timing(reads),
        validate=timing(validations),
        resumed_per_dispatch=counts["resumed"] / dispatches if dispatches and not issues else None,
        issues=len(issues),
        first_issues=issues[:10],
    )
    print(json.dumps(report, indent=2))
    print("REVIEW" if issues else "ACCOUNTED", "Coverage checks only. Compare performance separately with tracing off.")
    return not issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=int, required=True, help="Total requests in the isolated smoke run")
    parser.add_argument("--round", action="store_true", help="Account for every request in a drained KEEP round")
    parser.add_argument("--joint", action="store_true", help="Also require P8 V3 proxy, feedback and slot evidence")
    parser.add_argument("--observe", action="store_true", help="Allow the uncapped V3 control to run out of slots")
    parser.add_argument("--tickets", type=int, help="Proxy ticket_received delta")
    parser.add_argument("--external", type=int, help="D external_kv_transfer token delta")
    parser.add_argument("--wait-ms", type=int, help="Expected producer encoder_handoff_wait_ms")
    parser.add_argument("logs", nargs="+", type=Path, help="Log slices from all P and D ranks")
    args = parser.parse_args()
    try:
        counters = (args.tickets, args.external, args.wait_ms)
        if args.observe and not args.joint:
            parser.error("--observe requires --joint")
        if args.round:
            if any(value is None or value < 0 for value in counters):
                parser.error("--round requires nonnegative --tickets, --external and --wait-ms")
            raise SystemExit(
                0 if check_round(args.logs, args.expected, *counters, joint=args.joint, observe=args.observe) else 1
            )
        if args.joint:
            parser.error("--joint requires --round")
        if any(value is not None for value in counters):
            parser.error("round counters require --round")
        raise SystemExit(0 if check(args.logs, args.expected) else 1)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
