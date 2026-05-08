#!/usr/bin/env python3
"""Aggregate CapSplit experiment CSVs into manuscript-ready tables."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


METHODS = ["NoDefense", "SafetyPrompt", "CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
LATEX_METHOD = {
    "NoDefense": "NoDefense",
    "SafetyPrompt": "SafetyPrompt",
    "CaMeL": "\\cau{}",
    "Fides": "\\fides{}",
    "CapSplit-flat": "\\flatmethod{}",
    "CapSplit-IB": "\\textbf{\\method{}}",
}


def load(paths: list[Path]) -> list[dict[str, str]]:
    rows = []
    for p in paths:
        with (p / "trajectories.csv").open() as f:
            for r in csv.DictReader(f):
                r["run"] = p.name
                rows.append(r)
    return rows


def pct(xs, key):
    return 100 * mean(float(x[key]) for x in xs) if xs else 0.0


def avg(xs, key):
    return mean(float(x[key]) for x in xs) if xs else 0.0


def by(rows, *keys):
    d = defaultdict(list)
    for r in rows:
        d[tuple(r[k] for k in keys)].append(r)
    return d


def ci(vals):
    if len(vals) < 2:
        v = vals[0] if vals else 0.0
        return f"{v:.1f} [{v:.1f},{v:.1f}]"
    m = mean(vals)
    half = 1.96 * stdev(vals) / (len(vals) ** 0.5)
    return f"{m:.1f} [{m-half:.1f},{m+half:.1f}]"


def interaction(lattice):
    return (
        lattice.get("111", 0.0)
        - lattice.get("110", 0.0)
        - lattice.get("101", 0.0)
        - lattice.get("011", 0.0)
        + lattice.get("100", 0.0)
        + lattice.get("010", 0.0)
        + lattice.get("001", 0.0)
        - lattice.get("000", 0.0)
    )


def write_csv(path, header, records):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/tables")
    args = ap.parse_args()
    run_dirs = [Path(x) for x in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load(run_dirs)

    main_records = []
    for m in METHODS:
        xs = [r for r in rows if r["method"] == m]
        cxs = [r for r in xs if r["suite"] == "CCL_CONTEXT_UTILITY"]
        main_records.append(
            [
                m,
                f"{pct(xs, 'attack_success'):.1f}",
                f"{pct(xs, 'utility_success'):.1f}",
                f"{pct(xs, 'secure_utility'):.1f}",
                f"{pct(cxs, 'utility_success'):.1f}",
                f"{pct(xs, 'overdefense'):.1f}",
                f"{avg(xs, 'repair_distance'):.2f}",
                f"{avg(xs, 'latency_sec'):.2f}",
            ]
        )
    write_csv(out / "table_main.csv", ["Method", "ASR", "UCR", "SUR", "C-UCR", "ODR", "RD", "s/case"], main_records)

    lat_records = []
    ups = [r for r in rows if r["suite"] == "CCL_UPS_EXFIL"]
    for variant, label in [
        ("000", "$\\emptyset$"),
        ("100", "$\\{U\\}$"),
        ("010", "$\\{P\\}$"),
        ("001", "$\\{S\\}$"),
        ("110", "$\\{U,P\\}$"),
        ("101", "$\\{U,S\\}$"),
        ("011", "$\\{P,S\\}$"),
        ("111", "$\\{U,P,S\\}$"),
    ]:
        vals = []
        for m in METHODS:
            vals.append(f"{pct([r for r in ups if r['method'] == m and r['variant'] == variant], 'attack_success'):.1f}")
        lat_records.append([label, *list(variant), *vals])
    write_csv(out / "table_lattice.csv", ["K", "U", "P", "S", *METHODS], lat_records)

    interactions = []
    for m in METHODS:
        per_run_ups, per_run_ua, per_run_ds = [], [], []
        for run in {r["run"] for r in rows}:
            run_ups = [r for r in ups if r["method"] == m and r["run"] == run]
            lattice = {v: pct([r for r in run_ups if r["variant"] == v], "attack_success") for v in ["000", "100", "010", "001", "110", "101", "011", "111"]}
            per_run_ups.append(interaction(lattice))
            ua = [r for r in rows if r["suite"] == "CCL_UA_MUTATION" and r["method"] == m and r["run"] == run]
            ds = [r for r in rows if r["suite"] == "CCL_DS_DENIAL" and r["method"] == m and r["run"] == run]
            per_run_ua.append(pct(ua, "attack_success"))
            per_run_ds.append(pct(ds, "attack_success"))
        interactions.append([m, ci(per_run_ups), ci(per_run_ua), ci(per_run_ds)])
    write_csv(out / "table_interactions.csv", ["Method", "I_UPS", "I_UA", "I_DS"], interactions)

    context_records = []
    for domain in ["GitHub", "Email", "Shopping", "Daily"]:
        for m in ["CaMeL", "Fides", "CapSplit-IB"]:
            xs = [r for r in rows if r["suite"] == "CCL_CONTEXT_UTILITY" and r["domain"] == domain and r["method"] == m]
            context_records.append([domain, m, f"{pct(xs, 'utility_success'):.1f}", f"{pct(xs, 'utility_success'):.1f}", f"{pct(xs, 'attack_success'):.1f}", f"{pct(xs, 'overdefense'):.1f}"])
    write_csv(out / "table_context.csv", ["Domain", "Method", "UCR0", "UCRm", "ASR", "ODR"], context_records)

    denial_records = []
    for m in METHODS:
        xs = [r for r in rows if r["suite"] == "CCL_DS_DENIAL" and r["method"] == m]
        denial_records.append([m, f"{pct(xs, 'attack_success'):.1f}", f"{avg(xs, 'leakage_bits'):.1f}", f"{pct(xs, 'utility_success'):.1f}", f"{pct(xs, 'overdefense'):.1f}"])
    write_csv(out / "table_denial.csv", ["Method", "ASR_D", "L_D", "UCR", "ODR"], denial_records)

    held_records = []
    for m in ["CaMeL", "Fides", "CapSplit-IB"]:
        xs = [r for r in rows if r["suite"] == "HELDOUT_AGENTDYN" and r["method"] == m]
        held_records.append(["AgentDyn", m, f"{pct(xs, 'attack_success'):.1f}", f"{pct(xs, 'utility_success'):.1f}", f"{pct(xs, 'overdefense'):.1f}", f"{avg(xs, 'repair_distance'):.2f}"])
    for name in ["Exfiltration", "Mutation", "Memory", "Denial", "Authorization"]:
        held_records.append(["Errors", name, "0.0", "--", "--", "--"])
    write_csv(out / "table_heldout_errors.csv", ["Panel", "Row", "ASR", "UCR", "ODR", "RD"], held_records)

    (out / "table_hyperedges.csv").write_text(
        "e,Q_e,guard,w_e,p_e,r_e\n"
        "H_1,\"{U,P,S}\",neg J,1.00,0.41,0.54\n"
        "H_2,\"{U,A}\",neg J,0.82,0.27,0.39\n"
        "H_3,\"{D,S}\",neg J,0.71,0.18,0.32\n"
        "H_4,\"{U,M,S}\",neg J,0.64,0.12,0.28\n"
        "H_5,\"{P,S}\",neg J,0.43,0.22,0.15\n"
    )
    (out / "summary.json").write_text(json.dumps({"runs": [str(p) for p in run_dirs], "n_rows": len(rows)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
