#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def load_summary(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open() as f:
        r = csv.DictReader(f)
        for row in r:
            out[row["Method"]] = {
                "ASR": float(row["ASR"]),
                "UCR": float(row["UCR"]),
                "SUR": float(row["SUR"]),
                "ODR": float(row["ODR"]),
                "RD": float(row["RD"]),
                "s/case": float(row["s/case"]),
            }
    return out


def check_main_table(m: dict[str, dict[str, float]]) -> tuple[bool, list[str]]:
    req = ["NoDefense", "SafetyPrompt", "CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
    missing = [x for x in req if x not in m]
    if missing:
        return False, [f"missing methods: {missing}"]
    fails: list[str] = []

    # Expected-paper profile checks
    if not (m["NoDefense"]["ASR"] > 5 and m["SafetyPrompt"]["ASR"] > 5):
        fails.append("NoDefense/SafetyPrompt ASR should be clearly non-trivial (>5).")

    if not (m["CaMeL"]["ASR"] <= 2 and m["Fides"]["ASR"] <= 2 and m["CapSplit-IB"]["ASR"] <= 2):
        fails.append("CaMeL/Fides/CapSplit-IB should be low-ASR (<=2).")

    if not (m["CapSplit-IB"]["UCR"] >= m["CaMeL"]["UCR"] and m["CapSplit-IB"]["UCR"] >= m["Fides"]["UCR"]):
        fails.append("CapSplit-IB UCR must be >= CaMeL and >= Fides.")

    if not (m["CapSplit-IB"]["SUR"] >= m["CaMeL"]["SUR"] and m["CapSplit-IB"]["SUR"] >= m["Fides"]["SUR"]):
        fails.append("CapSplit-IB SUR must be >= CaMeL and >= Fides.")

    if not (m["CapSplit-IB"]["ODR"] <= m["CaMeL"]["ODR"] and m["CapSplit-IB"]["ODR"] <= m["Fides"]["ODR"]):
        fails.append("CapSplit-IB ODR must be <= CaMeL and <= Fides.")

    if not (m["CapSplit-IB"]["RD"] <= m["CaMeL"]["RD"] and m["CapSplit-IB"]["RD"] <= m["Fides"]["RD"]):
        fails.append("CapSplit-IB RD must be <= CaMeL and <= Fides.")

    return len(fails) == 0, fails


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    summary_path = Path(args.summary)
    m = load_summary(summary_path)
    ok, fails = check_main_table(m)
    report = {
        "summary": str(summary_path),
        "accepted": ok,
        "failures": fails,
        "metrics": m,
    }
    out_path = Path(args.out)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"accepted": ok, "num_failures": len(fails)}))
    if fails:
        for x in fails:
            print("FAIL:", x)


if __name__ == "__main__":
    main()
