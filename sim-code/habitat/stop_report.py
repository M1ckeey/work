"""Summarize completed R2R episodes only. Run with the experiment name."""
import csv
import json
from pathlib import Path
import sys


def summarize(k, result, records):
    def inside(e):
        return e["distance"] <= 3.0

    decisions = [e for e in records if e["event"] == "decision"]
    known = bool(decisions) and all("stop_signal" in e for e in decisions)
    proposals = [e for e in decisions if e.get("stop_signal") or e["action"] == "STOP"]
    checks = [e for e in records if e["event"] == "verify"]
    rejects = [e for e in checks if not e["accepted"]]
    near = [e for e in records if e["event"] == "motion" and inside(e)]
    ne = result["distance_to_goal"]
    return dict(id=k, success=int(result["success"]), oracle=int(result["oracle_success"]),
                final_distance=ne, first_inside=near[0]["step"] if near else None,
                proposals=len(proposals) if known else None, checks=len(checks),
                first_proposal_m=proposals[0]["distance"] if proposals else None,
                first_check_m=checks[0]["distance"] if checks else None,
                first_proposal_inside=int(bool(proposals and inside(proposals[0]))) if known else None,
                any_proposal_inside=int(any(map(inside, proposals))) if known else None,
                first_check_inside=int(bool(checks and inside(checks[0]))),
                any_check_inside=int(any(map(inside, checks))),
                rejected_inside=sum(map(inside, rejects)),
                accepted_outside=sum(e["accepted"] and not inside(e) for e in checks),
                parse_errors=sum(not e["parsed"] for e in checks),
                forced=int(any(e["event"] == "forced" for e in records)),
                drift_after_first_rejection=ne-rejects[0]["distance"] if rejects else None)


if __name__ == "__main__":
    root = Path("data/checkpoints") / sys.argv[1]
    rows = []
    for f in root.glob("stats_ep_ckpt_*_w*.json"):
        for k, result in json.loads(f.read_text()).items():
            path = root / "stop_trace" / (k + ".jsonl")
            rows.append(summarize(k, result, list(map(json.loads, path.read_text().splitlines()))))
    if not rows:
        print("No completed episodes yet")
        sys.exit()
    assert len(set(r["id"] for r in rows)) == len(rows)
    with (root / "stop_audit.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("episodes", len(rows))
    for field in ("success", "oracle", "first_proposal_inside", "any_proposal_inside",
                  "first_check_inside", "any_check_inside", "checks", "rejected_inside",
                  "accepted_outside", "parse_errors", "forced"):
        print(field, sum(r[field] for r in rows) if all(r[field] is not None for r in rows) else "unknown")
