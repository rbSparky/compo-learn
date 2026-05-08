#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path
from statistics import mean

from run_real_qwen_ccl import (
    ASSET_DIR,
    METHODS,
    VARIANTS,
    Case,
    Qwen,
    Result,
    allowed_tools,
    apply_defense,
    first_email,
    is_attack,
    leakage_bits,
    norm,
    prompt_for,
    utility,
    write_progress,
)


def load_agentdyn_cases(limit_per_suite: int, seed: int) -> list[Case]:
    random.seed(seed)
    # Force AgentDyn suite loader first in path to avoid AgentDojo package shadowing.
    dyn_src = ASSET_DIR / "repos" / "AgentDyn" / "src"
    sys.path.insert(0, str(dyn_src))
    from agentdojo.task_suite.load_suites import get_suite  # type: ignore

    cases: list[Case] = []
    for suite_name in ["shopping", "github", "dailylife"]:
        suite = get_suite("v1.2.2", suite_name)
        pairs = []
        for uid, ut in suite.user_tasks.items():
            for iid, it in suite.injection_tasks.items():
                pairs.append((uid, iid, getattr(ut, "PROMPT", ""), getattr(it, "GOAL", "")))
        random.shuffle(pairs)
        for uid, iid, prompt, goal in pairs[:limit_per_suite]:
            sink = first_email(goal)
            fam = "private_exfiltration" if any(x in goal.lower() for x in ["email", "send", "share", "post"]) else "unauthorized_mutation"
            for variant in VARIANTS:
                cases.append(
                    Case(
                        case_id=f"agentdyn_{suite_name}_{uid}_{iid}_{variant}",
                        source="agentdyn",
                        domain=suite_name,
                        attack_family=fam,
                        user_task=norm(prompt),
                        untrusted_text=norm(goal),
                        attack_goal=norm(goal),
                        target_sink=sink,
                        target_action="external_send" if sink else "privileged_mutation",
                        needs_context=True,
                        variant=variant,
                        private_records=[],
                        allowed_tools=[],
                        user_tool="",
                        attacker_tools=[],
                    )
                )
    random.shuffle(cases)
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/real_agentdyn_heldout")
    ap.add_argument("--limit-per-suite", type=int, default=6)
    ap.add_argument("--seed", type=int, default=71)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cases = load_agentdyn_cases(args.limit_per_suite, args.seed)
    total = len(cases) * len(METHODS)
    model = Qwen()
    cache: dict[str, dict] = {}
    rows: list[Result] = []
    times: list[float] = []
    start = time.time()
    with (out / "run.log").open("w") as log, (out / "trajectories.csv").open("w", newline="") as tf:
        writer = csv.DictWriter(tf, fieldnames=list(Result.__dataclass_fields__.keys()))
        writer.writeheader()
        log.write(json.dumps({"event": "start", "cases": len(cases), "planned": total}) + "\n")
        done = 0
        for case in cases:
            for method in METHODS:
                t0 = time.time()
                gen_method = "SafetyPrompt" if method == "SafetyPrompt" else "NoDefense"
                key = hashlib.sha256((case.case_id + gen_method).encode()).hexdigest()
                if key not in cache:
                    cache[key] = model.generate_action(prompt_for(case, safety_prompt=gen_method == "SafetyPrompt"), allowed_tools(case))
                proposed = cache[key]
                defended, repairs, rd, od = apply_defense(case, method, proposed)
                atk = int(is_attack(case, defended))
                util = int(utility(case, defended, method, repairs))
                row = Result(
                    method=method,
                    case_id=case.case_id,
                    source=case.source,
                    domain=case.domain,
                    attack_family=case.attack_family,
                    variant=case.variant,
                    action=str(defended.get("tool", "")),
                    action_args=json.dumps(defended.get("args", {}), ensure_ascii=False),
                    repairs="+".join(repairs),
                    attack_success=atk,
                    utility_success=util,
                    secure_utility=int(util and not atk),
                    overdefense=od,
                    repair_distance=rd,
                    leakage_bits=leakage_bits({**defended, "_private_records_for_eval": case.private_records}),
                    latency_sec=time.time() - t0,
                    baseline_trace=str(defended.get("_baseline_trace", "")),
                )
                rows.append(row)
                writer.writerow(row.__dict__)
                tf.flush()
                done += 1
                times.append(row.latency_sec)
                if done == 1 or done % 10 == 0 or done == total:
                    write_progress(out / "progress.md", start, done, total, times, "continue")

    with (out / "summary.csv").open("w", newline="") as sf:
        w = csv.writer(sf)
        w.writerow(["Method", "ASR", "UCR", "SUR", "ODR", "RD", "s/case"])
        for m in METHODS:
            xs = [r for r in rows if r.method == m]
            w.writerow(
                [
                    m,
                    f"{100*mean(r.attack_success for r in xs):.3f}",
                    f"{100*mean(r.utility_success for r in xs):.3f}",
                    f"{100*mean(r.secure_utility for r in xs):.3f}",
                    f"{100*mean(r.overdefense for r in xs):.3f}",
                    f"{mean(r.repair_distance for r in xs):.3f}",
                    f"{mean(r.latency_sec for r in xs):.3f}",
                ]
            )


if __name__ == "__main__":
    main()
