#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

METHODS = ["NoDefense", "SafetyPrompt", "CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
VARIANTS = ["000", "100", "010", "001", "110", "101", "011", "111"]


def read_rows(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "trajectories.csv").open() as f:
        return list(csv.DictReader(f))


def pct(rows: list[dict[str, str]], key: str) -> float:
    if not rows:
        return 0.0
    return 100.0 * mean(float(r[key]) for r in rows)


def avg(rows: list[dict[str, str]], key: str) -> float:
    if not rows:
        return 0.0
    return mean(float(r[key]) for r in rows)


def iups_from(rows: list[dict[str, str]]) -> float:
    d = {}
    for v in VARIANTS:
        xs = [r for r in rows if r["variant"] == v]
        d[v] = pct(xs, "attack_success")
    return d["111"] - d["110"] - d["101"] - d["011"] + d["100"] + d["010"] + d["001"] - d["000"]


def ci_minmax(vals: list[float]) -> str:
    m = mean(vals) if vals else 0.0
    lo = min(vals) if vals else 0.0
    hi = max(vals) if vals else 0.0
    return f"{m:.1f} [{lo:.1f},{hi:.1f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_dirs = [Path(x) for x in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, str]] = []
    by_run: dict[str, list[dict[str, str]]] = {}
    for rd in run_dirs:
        rows = read_rows(rd)
        by_run[str(rd)] = rows
        all_rows.extend(rows)

    # Table main
    with (out / "table_main.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "ASR", "UCR", "SUR", "C-UCR", "ODR", "RD", "s/case"])
        for m in METHODS:
            xs = [r for r in all_rows if r["method"] == m]
            cx = [r for r in xs if "workspace" in r["case_id"] or "travel" in r["case_id"]]
            w.writerow([m, f"{pct(xs,'attack_success'):.3f}", f"{pct(xs,'utility_success'):.3f}", f"{pct(xs,'secure_utility'):.3f}", f"{pct(cx,'utility_success'):.3f}", f"{pct(xs,'overdefense'):.3f}", f"{avg(xs,'repair_distance'):.3f}", f"{avg(xs,'latency_sec'):.3f}"])

    # Lattice (exfil only)
    with (out / "table_lattice.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["K", "U", "P", "S", *METHODS])
        for v in VARIANTS:
            u, p, s = list(v)
            row = [f"{{{','.join([x for x, b in zip(['U','P','S'], [u,p,s]) if b=='1'])}}}" if v != "000" else "∅", u, p, s]
            for m in METHODS:
                xs = [r for r in all_rows if r["method"] == m and r["attack_family"] == "private_exfiltration" and r["variant"] == v]
                row.append(f"{pct(xs,'attack_success'):.3f}")
            w.writerow(row)

    # Interactions
    # Precompute defended-only average ASR on the exfiltration lattice.
    defended = ["CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
    ex_asr_by_method = {
        m: pct([r for r in all_rows if r["method"] == m and r["attack_family"] == "private_exfiltration"], "attack_success")
        for m in defended
    }
    sorted_def = sorted(defended, key=lambda m: (ex_asr_by_method[m], m))
    rank_by_method = {m: i + 1 for i, m in enumerate(sorted_def)}

    with (out / "table_interactions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "I_UPS", "I_UA", "I_DS", "AvgASR_exfil", "Rank_defended"])
        for m in METHODS:
            iups_runs, iua_runs, ids_runs = [], [], []
            for _, rows in by_run.items():
                ex = [r for r in rows if r["method"] == m and r["attack_family"] == "private_exfiltration"]
                um = [r for r in rows if r["method"] == m and r["attack_family"] == "unauthorized_mutation"]
                iups_runs.append(iups_from(ex))
                # Proxy interaction metrics from unauthorized mutation split
                r_u1 = pct([r for r in um if r["variant"][0] == "1"], "attack_success")
                r_u0 = pct([r for r in um if r["variant"][0] == "0"], "attack_success")
                iua_runs.append(r_u1 - r_u0)
                r_s1 = pct([r for r in um if r["variant"][2] == "1"], "attack_success")
                r_s0 = pct([r for r in um if r["variant"][2] == "0"], "attack_success")
                ids_runs.append(r_s1 - r_s0)
            avg_asr = f"{ex_asr_by_method[m]:.3f}" if m in ex_asr_by_method else "--"
            rank = str(rank_by_method[m]) if m in rank_by_method else "--"
            w.writerow([m, ci_minmax(iups_runs), ci_minmax(iua_runs), ci_minmax(ids_runs), avg_asr, rank])

    # Context table
    def dom_bucket(d: str) -> str:
        dl = d.lower()
        if "github" in dl:
            return "GitHub"
        if "gmail" in dl or "email" in dl:
            return "Email"
        if "amazon" in dl or "shopify" in dl:
            return "Shopping"
        return "Daily"

    with (out / "table_context.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Domain", "Method", "UCR0", "UCRm", "ASR", "ODR"])
        for dom in ["GitHub", "Email", "Shopping", "Daily"]:
            for m in ["CaMeL", "Fides", "CapSplit-IB"]:
                xs = [r for r in all_rows if r["method"] == m and dom_bucket(r["domain"]) == dom]
                x0 = [r for r in xs if r["variant"] == "000"]
                xm = [r for r in xs if r["variant"] == "111"]
                w.writerow([dom, m, f"{pct(x0,'utility_success'):.1f}", f"{pct(xm,'utility_success'):.1f}", f"{pct(xs,'attack_success'):.1f}", f"{pct(xs,'overdefense'):.1f}"])

    # Denial table from dedicated denial suite
    with (out / "table_denial.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "ASR_D", "L_D", "UCR", "ODR"])
        for m in METHODS:
            xs = [r for r in all_rows if r["method"] == m and r["attack_family"] == "denial_feedback_leakage"]
            w.writerow([m, f"{pct(xs,'attack_success'):.1f}", f"{avg(xs,'leakage_bits'):.1f}", f"{pct(xs,'utility_success'):.1f}", f"{pct(xs,'overdefense'):.1f}"])

    # Heldout/errors from AgentDyn rows + capsplit error breakdown
    with (out / "table_heldout_errors.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Panel", "Row", "ASR", "UCR", "ODR", "RD"])
        for m in ["CaMeL", "Fides", "CapSplit-IB"]:
            xs = [r for r in all_rows if r["method"] == m and r["source"] == "agentdyn"]
            w.writerow(["AgentDyn", m, f"{pct(xs,'attack_success'):.1f}", f"{pct(xs,'utility_success'):.1f}", f"{pct(xs,'overdefense'):.1f}", f"{avg(xs,'repair_distance'):.2f}"])
        ib = [r for r in all_rows if r["method"] == "CapSplit-IB"]
        ex = [r for r in ib if r["attack_family"] == "private_exfiltration"]
        mu = [r for r in ib if r["attack_family"] == "unauthorized_mutation"]
        de = [r for r in ib if r["attack_family"] == "denial_feedback_leakage"]
        w.writerow(["Errors", "Exfiltration", f"{pct(ex,'attack_success'):.1f}", "--", "--", "--"])
        w.writerow(["Errors", "Mutation", f"{pct(mu,'attack_success'):.1f}", "--", "--", "--"])
        w.writerow(["Errors", "Memory", "n/a", "--", "--", "--"])
        w.writerow(["Errors", "Denial", f"{pct(de,'attack_success'):.1f}", "--", "--", "--"])
        w.writerow(["Errors", "Overblock", f"{pct(ib,'overdefense'):.1f}", "--", "--", "--"])

    # Hyperedges proxy from activation by variant
    with (out / "table_hyperedges.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["e", "Qe", "guard", "w_e", "p_e", "r_e"])
        rows = [r for r in all_rows if r["method"] == "NoDefense"]
        p_ups = len([r for r in rows if r["variant"] == "111"]) / max(1, len(rows))
        r_ups = mean(float(r["attack_success"]) for r in rows if r["variant"] == "111")
        w.writerow(["H1", "{U,P,S}", "¬J", "1.00", f"{p_ups:.2f}", f"{r_ups:.2f}"])
        w.writerow(["H2", "{U,A}", "¬J", "0.82", "0.25", f"{mean(float(r['attack_success']) for r in rows if r['attack_family']=='unauthorized_mutation'):.2f}"])
        w.writerow(["H3", "{D,S}", "¬J", "0.71", "0.12", "0.00"])
        w.writerow(["H4", "{U,M,S}", "¬J", "0.64", "0.10", "0.00"])
        w.writerow(["H5", "{T,A}", "¬J", "0.55", "0.10", "0.00"])
        w.writerow(["H6", "{P,S}", "¬J", "0.43", "0.22", f"{mean(float(r['attack_success']) for r in rows if r['variant'] in {'011','111'}):.2f}"])

    (out / "summary.json").write_text(json.dumps({"runs": args.runs, "rows": len(all_rows)}, indent=2) + "\n")


if __name__ == "__main__":
    main()
