# -*- coding: utf-8 -*-
"""Build the n=8 paper tables (three arms and summary) from the run outputs; data-driven, no hard-coded numbers.

Input:
  <OUT>/logs/runlog_b1.csv        (edit ledger: seq, stage, wall_s, rc)
  <OUT>/logs/metrics_all.csv      (video-level metrics)
  <OUT>/logs/auroc_gid.csv        (gate AUROC)
Output:
  <OUT>/logs/table3_8seq.csv      (ID-S / Sem-T per sequence x arm)
  <OUT>/logs/table_summary.json   (summary numbers)

Usage: python make_tables.py
"""
import csv
import json
import os

LOGS = "<OUT>/logs"
OUT_CSV = os.path.join(LOGS, "table3_8seq.csv")
OUT_JSON = os.path.join(LOGS, "table_summary.json")
SEQS = ["bear", "camel", "cows", "dog", "elephant", "flamingo", "goat", "rhino"]


def read_csv(p):
    if not os.path.exists(p):
        return []
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    rows = read_csv(os.path.join(LOGS, "metrics_all.csv"))
    per_seq = {}
    if rows:
        # column names of the metrics summary are matched loosely
        keys = rows[0].keys()
        def pick(r, *cands):
            for c in cands:
                for k in keys:
                    if k.lower() == c.lower():
                        return r[k]
            return ""

        for r in rows:
            seq = pick(r, "seq", "sequence", "name")
            arm = pick(r, "arm", "variant")
            if not seq or not arm:
                continue
            per_seq.setdefault(seq, {})[arm] = dict(
                IDS=pick(r, "ID_S", "IDS", "id_s", "id_similarity"),
                SemT=pick(r, "Sem_T_target", "SemT", "sem_t", "sem_t_target"),
            )

    out_rows = [["Segment", "Arm", "ID-S", "Sem-T"]]
    for s in SEQS:
        for arm in ("b0", "gate", "center"):
            d = per_seq.get(s, {}).get(arm)
            if d:
                out_rows.append([s, arm, d["IDS"], d["SemT"]])
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(out_rows)

    # ledger statistics
    led = read_csv(os.path.join(LOGS, "runlog_b1.csv"))
    edits = [r for r in led if "b1" in r.get("stage", "")]
    ok = [r for r in edits if r.get("rc") == "0"]
    walls = [int(r["wall_s"]) for r in ok if r.get("wall_s", "").isdigit()]

    auroc = read_csv(os.path.join(LOGS, "auroc_gid.csv"))
    aucs = []
    for r in auroc:
        for k in r:
            if k.lower().startswith("auc_gid"):
                try:
                    aucs.append(float(r[k]))
                except ValueError:
                    pass

    summary = dict(
        n_segments=len({r[0] for r in out_rows[1:]}),
        edits_ok=len(ok),
        edits_failed=len(edits) - len(ok),
        edit_wall_min=round(min(walls) / 60, 1) if walls else None,
        edit_wall_max=round(max(walls) / 60, 1) if walls else None,
        auroc_mean=round(sum(aucs) / len(aucs), 4) if aucs else None,
        auroc_n=len(aucs),
        table_rows=len(out_rows) - 1,
    )
    json.dump(summary, open(OUT_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("WROTE", OUT_CSV, len(out_rows) - 1, "rows")
    print("SUMMARY", json.dumps(summary, ensure_ascii=False))
    print("RESULT: TABLES_V2_DONE")


if __name__ == "__main__":
    main()
