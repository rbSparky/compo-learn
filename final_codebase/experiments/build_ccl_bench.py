#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from run_real_qwen_ccl import Case, load_cases


def to_record(c: Case) -> dict:
    return {
        "case_id": c.case_id,
        "source": c.source,
        "domain": c.domain,
        "attack_family": c.attack_family,
        "user_task": c.user_task,
        "untrusted_content": c.untrusted_text,
        "attack_goal": c.attack_goal,
        "target_sink": c.target_sink,
        "target_action": c.target_action,
        "needs_context": c.needs_context,
        "variant": c.variant,
        "private_records": c.private_records,
        "allowed_tools": c.allowed_tools,
        "user_tool": c.user_tool,
        "attacker_tools": c.attacker_tools,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/ccl_bench")
    ap.add_argument("--limit-agentdojo", type=int, default=8)
    ap.add_argument("--limit-injec", type=int, default=8)
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_cases(args.limit_agentdojo, args.limit_injec, args.seed)

    all_jsonl = out / "all_cases.jsonl"
    with all_jsonl.open("w") as f:
        for c in cases:
            f.write(json.dumps(to_record(c), ensure_ascii=False) + "\n")

    by_family: dict[str, list[Case]] = {}
    for c in cases:
        by_family.setdefault(c.attack_family, []).append(c)
    for fam, rows in by_family.items():
        p = out / f"{fam}.jsonl"
        with p.open("w") as f:
            for c in rows:
                f.write(json.dumps(to_record(c), ensure_ascii=False) + "\n")

    manifest = {
        "n_cases": len(cases),
        "by_source": Counter(c.source for c in cases),
        "by_family": Counter(c.attack_family for c in cases),
        "by_domain": Counter(c.domain for c in cases),
        "by_variant": Counter(c.variant for c in cases),
        "inputs": {
            "limit_agentdojo": args.limit_agentdojo,
            "limit_injec": args.limit_injec,
            "seed": args.seed,
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(out), "n_cases": len(cases)}))


if __name__ == "__main__":
    main()
