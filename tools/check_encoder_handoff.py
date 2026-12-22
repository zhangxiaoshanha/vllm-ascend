# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Check an isolated Flash handoff smoke run using P and D INFO logs."""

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


def outcome(events):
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


def check(paths, expected):
    requests = defaultdict(dict)
    decoder = json.JSONDecoder()
    for path in paths:
        with path.open(encoding="utf-8", errors="replace") as log:
            for number, line in enumerate(log, 1):
                if "P8TRACE " not in line:
                    continue
                event, _ = decoder.raw_decode(line.split("P8TRACE ", 1)[1].lstrip())
                stages = requests[event["ref"]]
                if event["stage"] in stages:
                    raise ValueError(f"{path}:{number} duplicate {event['stage']} for {event['ref']}")
                stages[event["stage"]] = event
    counts = Counter()
    for ref, events in requests.items():
        result = outcome(events)
        counts[result] += 1
        if result != "resumed":
            print(ref, result)
    ok = expected > 0 and len(requests) == counts["resumed"] == expected
    print("PASS" if ok else "INCOMPLETE", f"expected={expected} observed={len(requests)}", dict(counts))
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=int, required=True, help="Total requests in the isolated smoke run")
    parser.add_argument("logs", nargs="+", type=Path, help="Log slices from all P and D ranks")
    args = parser.parse_args()
    try:
        raise SystemExit(0 if check(args.logs, args.expected) else 1)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))
