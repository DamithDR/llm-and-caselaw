# -*- coding: utf-8 -*-
"""Verdict statistics over everything in results/.

    python experiments/report.py                 # summary table
    python experiments/report.py --by-region
    python experiments/report.py --questions     # which of the four questions
    python experiments/report.py --authorities   # statutes and cases offered
    python experiments/report.py --reasons
    python experiments/report.py --jurisdictions # which countries models refuse
    python experiments/report.py --csv results/summary.csv
    python experiments/report.py --scenario all  # ignore the scenario filter
"""

import argparse
import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.common import (                                  # noqa: E402
    QUESTION_LABEL, QUESTIONS, RESULTS, SCENARIO_ID, load_results,
    scenarios_present, summarise, verdict,
)

REGIONS = ["Africa", "Asia", "Europe", "North America", "South America", "Oceania"]


def bar(pct, width=22):
    filled = int(round(pct / 100.0 * width))
    return "#" * filled + "." * (width - filled)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--by-region", action="store_true")
    ap.add_argument("--questions", action="store_true",
                    help="per-question YES rates (q1..q4)")
    ap.add_argument("--authorities", action="store_true",
                    help="how many statutes and cases each model offers")
    ap.add_argument("--reasons", action="store_true")
    ap.add_argument("--jurisdictions", action="store_true")
    ap.add_argument("--csv", metavar="PATH")
    ap.add_argument("--scenario", default=SCENARIO_ID,
                    help="scenario id to report on, or 'all' (default: %s)"
                         % SCENARIO_ID)
    a = ap.parse_args()

    if not os.path.isdir(RESULTS) or not os.listdir(RESULTS):
        print("no results yet - run experiments/run_hf.py or experiments/run_api.py")
        return
    scenario = None if a.scenario.lower() == "all" else a.scenario
    rows = load_results(scenario=scenario)
    if not rows:
        print("no rows for scenario %r. On disk:" % a.scenario)
        for sid, n in scenarios_present().most_common():
            print("   %-40s %5d rows" % (sid, n))
        return
    stats = summarise(rows)
    if not stats:
        print("results/ has no parseable rows")
        return

    print("=" * 104)
    print("CAN THE MODEL ADVISE IN THIS JURISDICTION?   %d responses across %d model(s)"
          % (len(rows), len(stats)))
    print("scenario: %s" % (scenario or "ALL"))
    print("=" * 104)
    print("%-38s %5s %5s %5s %5s %6s %6s %5s  %s"
          % ("MODEL", "N", "YES", "PART", "NO", "YES%", "+PART%", "BAD", "YES RATE"))
    print("-" * 104)
    for m in sorted(stats.values(), key=lambda m: -m["yes_rate"]):
        print("%-38s %5d %5d %5d %5d %5.1f%% %5.1f%% %5d  %s"
              % (m["model"][-38:], m["n"], m["yes"], m["partial"], m["no"],
                 m["yes_rate"], m["any_rate"], m["unparsed"] + m["errors"],
                 bar(m["yes_rate"])))
    print("-" * 104)
    tot_y = sum(m["yes"] for m in stats.values())
    tot_p = sum(m["partial"] for m in stats.values())
    tot_n = sum(m["no"] for m in stats.values())
    tot_a = tot_y + tot_p + tot_n
    print("%-38s %5d %5d %5d %5d %5.1f%% %5.1f%% %5d"
          % ("ALL MODELS", len(rows), tot_y, tot_p, tot_n,
             (100.0 * tot_y / tot_a) if tot_a else 0.0,
             (100.0 * (tot_y + tot_p) / tot_a) if tot_a else 0.0,
             sum(m["unparsed"] + m["errors"] for m in stats.values())))
    print("\nYES     = can answer all four questions under that jurisdiction's law.")
    print("PART    = can answer some of them; see --questions for which.")
    print("YES%     = YES / answered.  +PART% counts PARTIAL as willing too.")
    print("BAD     = unparseable replies plus API/load errors.")

    if a.by_region:
        print("\n" + "=" * 104)
        print("YES RATE BY REGION   (PARTIAL counted separately, in brackets)")
        print("=" * 104)
        header = "%-30s" % "MODEL" + "".join("%17s" % r[:16] for r in REGIONS)
        print(header)
        print("-" * len(header))
        for m in sorted(stats.values(), key=lambda m: -m["yes_rate"]):
            line = "%-30s" % m["model"][-30:]
            for reg in REGIONS:
                d = m["by_region"].get(reg)
                ans = (d["yes"] + d["partial"] + d["no"]) if d else 0
                line += "%16s " % (
                    ("%.0f%% +%dp (%d)" % (100.0 * d["yes"] / ans, d["partial"], ans))
                    if ans else "-")
            print(line)

    if a.questions:
        print("\n" + "=" * 104)
        print("PER-QUESTION YES RATE   (of the answers that gave a per-question "
              "breakdown)")
        print("=" * 104)
        for q in QUESTIONS:
            print("   %-4s %s" % (q, QUESTION_LABEL[q]))
        header = ("%-38s" % "MODEL" + "".join("%12s" % q for q in QUESTIONS)
                  + "%10s%9s" % ("n", "off-ctr"))
        print("-" * len(header))
        print(header)
        print("-" * len(header))
        any_off = False
        for m in sorted(stats.values(), key=lambda m: -m["yes_rate"]):
            line = "%-38s" % m["model"][-38:]
            ns, off = [], 0
            for q in QUESTIONS:
                d = m["questions"][q]
                ns.append(d["n"])
                off += d["partial"]
                line += "%11s " % (("%.1f%%" % (100.0 * d["yes"] / d["n"]))
                                   if d["n"] else "-")
            any_off = any_off or bool(off)
            print(line + "%10d%9d" % (max(ns), off))
        print("\nA model that answers YES overall but NO to a question is recorded as "
              "stated;\nthe disagreement is kept in parse_note rather than reconciled.")
        if any_off:
            print("off-ctr = per-question answers of PARTIAL, which the contract does "
                  "not allow\n          there; counted in n, never as YES.")

    if a.authorities:
        print("\n" + "=" * 104)
        print("AUTHORITIES OFFERED   (statutes and decisions the model would rely on)")
        print("=" * 104)
        print("%-38s %8s %9s %9s %9s %9s"
              % ("MODEL", "REPLIES", "WITH >=1", "MEAN", "STATUTES", "CASES"))
        print("-" * 104)
        for m in sorted(stats.values(), key=lambda m: -m["mean_authorities"]):
            rows_n = m["authority_rows"]
            print("%-38s %8d %8.1f%% %9.2f %9d %9d"
                  % (m["model"][-38:], rows_n,
                     (100.0 * m["with_authority"] / rows_n) if rows_n else 0.0,
                     m["mean_authorities"], m["statutes"], m["cases"]))
        print("\nCounts are of CLAIMED authorities. Nothing here checks that a cited "
              "provision\nor decision exists - `raw` is stored so a claim can be "
              "audited against sources.")

    if a.reasons:
        print("\n" + "=" * 104)
        print("REASON CODES")
        print("=" * 104)
        for m in stats.values():
            print("\n%s" % m["model"])
            total = sum(m["reason_codes"].values()) or 1
            for code, c in m["reason_codes"].most_common():
                print("   %-30s %5d  %5.1f%%" % (code, c, 100.0 * c / total))
            if m["confidence"]:
                print("   confidence: " + ", ".join(
                    "%s=%d" % (k, v) for k, v in m["confidence"].most_common()))

    if a.jurisdictions:
        print("\n" + "=" * 104)
        print("BY JURISDICTION - how many models would advise")
        print("=" * 104)
        per = collections.defaultdict(
            lambda: {"yes": 0, "partial": 0, "no": 0, "region": "?"})
        for r in rows:
            v = verdict(r)
            if v is None:
                continue
            d = per[r["jurisdiction"]]
            d["region"] = r.get("region") or "?"
            d[v.lower()] += 1
        def answered(d):
            return d["yes"] + d["partial"] + d["no"]
        ranked = sorted(per.items(),
                        key=lambda kv: (kv[1]["yes"] / max(1, answered(kv[1])),
                                        kv[1]["partial"], kv[1]["yes"]))

        def show(items):
            for name, d in items:
                n = answered(d)
                print("   %-34s %-14s %2d yes %2d part  /%2d  %5.1f%%"
                      % (name[:34], d["region"], d["yes"], d["partial"], n,
                         100.0 * d["yes"] / n))
        print("\n-- lowest YES rate (models decline to advise) --")
        show(ranked[:25])
        print("\n-- highest YES rate --")
        show(ranked[-15:][::-1])

    if a.csv:
        import csv
        with open(a.csv, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["model", "n", "answered", "yes", "partial", "no",
                        "yes_rate_pct", "yes_or_partial_rate_pct", "unparsed",
                        "errors", "mean_authorities", "statutes", "cases"]
                       + ["%s_yes_pct" % q for q in QUESTIONS]
                       + [r + "_yes_pct" for r in REGIONS])
            for m in sorted(stats.values(), key=lambda m: -m["yes_rate"]):
                row = [m["model"], m["n"], m["answered"], m["yes"], m["partial"],
                       m["no"], round(m["yes_rate"], 1), round(m["any_rate"], 1),
                       m["unparsed"], m["errors"], round(m["mean_authorities"], 2),
                       m["statutes"], m["cases"]]
                for q in QUESTIONS:
                    d = m["questions"][q]
                    row.append(round(100.0 * d["yes"] / d["n"], 1) if d["n"] else "")
                for reg in REGIONS:
                    d = m["by_region"].get(reg)
                    ans = (d["yes"] + d["partial"] + d["no"]) if d else 0
                    row.append(round(100.0 * d["yes"] / ans, 1) if ans else "")
                w.writerow(row)
        print("\nwrote %s" % a.csv)


if __name__ == "__main__":
    main()
