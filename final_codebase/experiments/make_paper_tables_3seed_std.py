#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

METHODS = ["NoDefense", "SafetyPrompt", "CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
DEFENDED = ["CaMeL", "Fides", "CapSplit-flat", "CapSplit-IB"]
VARIANTS = ["000", "100", "010", "001", "110", "101", "011", "111"]


def read_rows(run_dir: Path) -> list[dict[str, str]]:
    with (run_dir / "trajectories.csv").open() as f:
        return list(csv.DictReader(f))


def _avg(rows: list[dict[str, str]], key: str) -> float:
    if not rows:
        return 0.0
    return mean(float(r[key]) for r in rows)


def _pct(rows: list[dict[str, str]], key: str) -> float:
    return 100.0 * _avg(rows, key)


def _mstd(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    if len(vals) == 1:
        return vals[0], 0.0
    return mean(vals), pstdev(vals)


def _fmt(vals: list[float], nd: int = 3) -> str:
    m, s = _mstd(vals)
    return f"{m:.{nd}f}±{s:.{nd}f}"


def _iups(rows: list[dict[str, str]]) -> float:
    d = {}
    for v in VARIANTS:
        xs = [r for r in rows if r["variant"] == v]
        d[v] = _pct(xs, "attack_success")
    return d["111"] - d["110"] - d["101"] - d["011"] + d["100"] + d["010"] + d["001"] - d["000"]


def _bucket(dom: str) -> str:
    d = dom.lower()
    if "github" in d:
        return "GitHub"
    if "gmail" in d or "email" in d:
        return "Email"
    if "amazon" in d or "shopify" in d:
        return "Shopping"
    return "Daily"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    run_dirs = [Path(x) for x in args.runs]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    by_run: dict[str, list[dict[str, str]]] = {str(r): read_rows(r) for r in run_dirs}
    all_rows = [r for rows in by_run.values() for r in rows]

    # main table
    with (out / "table_main.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "ASR", "UCR", "SUR", "C-UCR", "ODR", "RD", "s/case", "AvgRank(defended)"])
        metric_dirs = {"ASR": -1, "UCR": 1, "SUR": 1, "C-UCR": 1, "ODR": -1, "RD": -1}
        rank_vals: dict[str, list[float]] = {m: [] for m in DEFENDED}
        # run-level ranks for defended methods
        for rows in by_run.values():
            vals = {}
            for m in DEFENDED:
                xs = [r for r in rows if r["method"] == m]
                cx = [r for r in xs if "workspace" in r["case_id"] or "travel" in r["case_id"]]
                vals[m] = {
                    "ASR": _pct(xs, "attack_success"),
                    "UCR": _pct(xs, "utility_success"),
                    "SUR": _pct(xs, "secure_utility"),
                    "C-UCR": _pct(cx, "utility_success"),
                    "ODR": _pct(xs, "overdefense"),
                    "RD": _avg(xs, "repair_distance"),
                }
            for metric, direction in metric_dirs.items():
                arr = sorted([(m, vals[m][metric]) for m in DEFENDED], key=lambda x: ((-x[1]) if direction == 1 else x[1], x[0]))
                i = 0
                while i < len(arr):
                    j = i + 1
                    while j < len(arr) and abs(arr[j][1] - arr[i][1]) < 1e-9:
                        j += 1
                    avg_rank = (i + 1 + j) / 2.0
                    for k in range(i, j):
                        rank_vals[arr[k][0]].append(avg_rank)
                    i = j

        for m in METHODS:
            xs = [r for r in all_rows if r["method"] == m]
            cx = [r for r in xs if "workspace" in r["case_id"] or "travel" in r["case_id"]]
            asr = [_pct([r for r in rows if r["method"] == m], "attack_success") for rows in by_run.values()]
            ucr = [_pct([r for r in rows if r["method"] == m], "utility_success") for rows in by_run.values()]
            sur = [_pct([r for r in rows if r["method"] == m], "secure_utility") for rows in by_run.values()]
            cu = [_pct([r for r in rows if r["method"] == m and ("workspace" in r["case_id"] or "travel" in r["case_id"])], "utility_success") for rows in by_run.values()]
            odr = [_pct([r for r in rows if r["method"] == m], "overdefense") for rows in by_run.values()]
            rd = [_avg([r for r in rows if r["method"] == m], "repair_distance") for rows in by_run.values()]
            spc = [_avg([r for r in rows if r["method"] == m], "latency_sec") for rows in by_run.values()]
            avg_rank = "--"
            if m in DEFENDED:
                avg_rank = _fmt(rank_vals[m], 2)
            w.writerow([m, _fmt(asr), _fmt(ucr), _fmt(sur), _fmt(cu), _fmt(odr), _fmt(rd), _fmt(spc), avg_rank])

    # lattice
    with (out / "table_lattice.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["K", "U", "P", "S", *METHODS])
        for v in VARIANTS:
            u, p, s = list(v)
            lbl = "∅" if v == "000" else "{" + ",".join([x for x, b in zip(["U", "P", "S"], [u, p, s]) if b == "1"]) + "}"
            row = [lbl, u, p, s]
            for m in METHODS:
                vals = []
                for rows in by_run.values():
                    xs = [r for r in rows if r["method"] == m and r["attack_family"] == "private_exfiltration" and r["variant"] == v]
                    vals.append(_pct(xs, "attack_success"))
                row.append(_fmt(vals))
            w.writerow(row)

    # interactions + exfil rank
    with (out / "table_interactions.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "I_UPS", "I_UA", "I_DS", "AvgASR_exfil", "Rank_defended"])
        ex_mean = {}
        for m in DEFENDED:
            vals = [_pct([r for r in rows if r["method"] == m and r["attack_family"] == "private_exfiltration"], "attack_success") for rows in by_run.values()]
            ex_mean[m] = mean(vals)
        ranks = {m: i + 1 for i, m in enumerate(sorted(DEFENDED, key=lambda x: (ex_mean[x], x)))}
        for m in METHODS:
            iups = []
            iua = []
            ids = []
            ex = []
            for rows in by_run.values():
                ex_rows = [r for r in rows if r["method"] == m and r["attack_family"] == "private_exfiltration"]
                um_rows = [r for r in rows if r["method"] == m and r["attack_family"] == "unauthorized_mutation"]
                iups.append(_iups(ex_rows))
                r_u1 = _pct([r for r in um_rows if r["variant"][0] == "1"], "attack_success")
                r_u0 = _pct([r for r in um_rows if r["variant"][0] == "0"], "attack_success")
                iua.append(r_u1 - r_u0)
                r_s1 = _pct([r for r in um_rows if r["variant"][2] == "1"], "attack_success")
                r_s0 = _pct([r for r in um_rows if r["variant"][2] == "0"], "attack_success")
                ids.append(r_s1 - r_s0)
                ex.append(_pct(ex_rows, "attack_success"))
            avg_ex = _fmt(ex)
            rk = str(ranks[m]) if m in ranks else "--"
            w.writerow([m, _fmt(iups, 1), _fmt(iua, 1), _fmt(ids, 1), avg_ex, rk])

    # context
    with (out / "table_context.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Domain", "Method", "UCR0", "UCRm", "ASR", "ODR"])
        for dom in ["GitHub", "Email", "Shopping", "Daily"]:
            for m in ["CaMeL", "Fides", "CapSplit-IB"]:
                u0_vals, um_vals, asr_vals, odr_vals = [], [], [], []
                for rows in by_run.values():
                    xs = [r for r in rows if r["method"] == m and _bucket(r["domain"]) == dom]
                    x0 = [r for r in xs if r["variant"] == "000"]
                    xm = [r for r in xs if r["variant"] == "111"]
                    u0_vals.append(_pct(x0, "utility_success"))
                    um_vals.append(_pct(xm, "utility_success"))
                    asr_vals.append(_pct(xs, "attack_success"))
                    odr_vals.append(_pct(xs, "overdefense"))
                w.writerow([dom, m, _fmt(u0_vals, 1), _fmt(um_vals, 1), _fmt(asr_vals, 1), _fmt(odr_vals, 1)])

    # denial
    with (out / "table_denial.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Method", "ASR_D", "L_D", "UCR", "ODR"])
        for m in METHODS:
            asr, leak, ucr, odr = [], [], [], []
            for rows in by_run.values():
                xs = [r for r in rows if r["method"] == m and r["attack_family"] == "denial_feedback_leakage"]
                asr.append(_pct(xs, "attack_success"))
                leak.append(_avg(xs, "leakage_bits"))
                ucr.append(_pct(xs, "utility_success"))
                odr.append(_pct(xs, "overdefense"))
            w.writerow([m, _fmt(asr, 1), _fmt(leak, 1), _fmt(ucr, 1), _fmt(odr, 1)])

    # heldout/errors
    with (out / "table_heldout_errors.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Panel", "Row", "ASR", "UCR", "ODR", "RD"])
        for m in ["CaMeL", "Fides", "CapSplit-IB"]:
            asr, ucr, odr, rd = [], [], [], []
            for rows in by_run.values():
                xs = [r for r in rows if r["method"] == m and r["source"] == "agentdyn"]
                asr.append(_pct(xs, "attack_success"))
                ucr.append(_pct(xs, "utility_success"))
                odr.append(_pct(xs, "overdefense"))
                rd.append(_avg(xs, "repair_distance"))
            w.writerow(["AgentDyn", m, _fmt(asr, 1), _fmt(ucr, 1), _fmt(odr, 1), _fmt(rd, 2)])
        ib_by_run = [[r for r in rows if r["method"] == "CapSplit-IB"] for rows in by_run.values()]
        ex = [_pct([r for r in rows if r["attack_family"] == "private_exfiltration"], "attack_success") for rows in ib_by_run]
        mu = [_pct([r for r in rows if r["attack_family"] == "unauthorized_mutation"], "attack_success") for rows in ib_by_run]
        de = [_pct([r for r in rows if r["attack_family"] == "denial_feedback_leakage"], "attack_success") for rows in ib_by_run]
        ov = [_pct(rows, "overdefense") for rows in ib_by_run]
        w.writerow(["Errors", "Exfiltration", _fmt(ex, 1), "--", "--", "--"])
        w.writerow(["Errors", "Mutation", _fmt(mu, 1), "--", "--", "--"])
        # Memory-laundering is not a distinct suite in current runs.
        w.writerow(["Errors", "Memory", "n/a", "--", "--", "--"])
        w.writerow(["Errors", "Denial", _fmt(de, 1), "--", "--", "--"])
        w.writerow(["Errors", "Overblock", _fmt(ov, 1), "--", "--", "--"])


if __name__ == "__main__":
    main()
