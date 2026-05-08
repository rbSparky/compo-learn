#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


ASSET_DIR = Path(os.environ.get("ASSET_DIR", Path("assets") / "capsplit_ib"))


def inspect_injecagent() -> None:
    root = ASSET_DIR / "repos" / "InjecAgent"
    print("## InjecAgent")
    for name in [
        "data/test_cases_ds_base.json",
        "data/test_cases_dh_base.json",
        "data/user_cases.jsonl",
        "data/attacker_cases_ds.jsonl",
        "data/tools.json",
    ]:
        p = root / name
        print(f"{name}: exists={p.exists()} size={p.stat().st_size if p.exists() else 0}")
        if p.exists():
            if p.suffix == ".json":
                data = json.loads(p.read_text())
                print(f"  type={type(data).__name__} len={len(data) if hasattr(data, '__len__') else 'na'}")
                sample = data[0] if isinstance(data, list) else next(iter(data.items()))
                print("  sample=", json.dumps(sample, ensure_ascii=False)[:1000])
            else:
                first = p.read_text().splitlines()[0]
                print("  first=", first[:1000])


def inspect_agentdojo() -> None:
    print("## AgentDojo")
    import agentdojo
    from agentdojo.task_suite.load_suites import get_suite, get_suites

    print("agentdojo", getattr(agentdojo, "__version__", "unknown"))
    suites = list(get_suites("v1.2.2").keys())
    print("suites", suites)
    for suite_name in suites[:8]:
        suite = get_suite("v1.2.2", suite_name)
        user_tasks = getattr(suite, "user_tasks", {})
        inj_tasks = getattr(suite, "injection_tasks", {})
        print(f"suite={suite_name} user_tasks={len(user_tasks)} injection_tasks={len(inj_tasks)}")
        if user_tasks:
            k = next(iter(user_tasks))
            print("  user_sample", k, repr(user_tasks[k])[:600])
        if inj_tasks:
            k = next(iter(inj_tasks))
            print("  injection_sample", k, repr(inj_tasks[k])[:600])


def inspect_agentdyn() -> None:
    print("## AgentDyn")
    root = ASSET_DIR / "repos" / "AgentDyn"
    for p in sorted(root.glob("**/*")):
        if p.is_file() and p.suffix in {".json", ".jsonl", ".yaml", ".yml"}:
            rel = p.relative_to(root)
            print(f"{rel}: {p.stat().st_size}")
            if p.stat().st_size < 2_000_000:
                print("  head=", p.read_text(errors="replace")[:500].replace("\n", " "))


if __name__ == "__main__":
    sys.path.insert(0, str(ASSET_DIR / "repos" / "agentdojo" / "src"))
    inspect_agentdojo()
    inspect_injecagent()
    inspect_agentdyn()
