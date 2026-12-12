# -*- coding: utf-8 -*-
"""Recompute every headline number of the paper from data/ (no GPU needed).

Usage:  python verify_numbers.py
Exit 0 and "ALL NUMBERS VERIFIED" on success.
"""
import csv
import json
import os
import random
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
B = 20000
SEED = 20261121
fails = []


def rows(name):
    p = os.path.join(DATA, name)
    if not os.path.exists(p):
        raise SystemExit("missing data file: " + p)
    with open(p, encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]


def chk(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def boot_ci(xs, b=B, seed=SEED):
    rnd = random.Random(seed)
    n = len(xs)
    vals = sorted(statistics.mean([xs[rnd.randrange(n)] for _ in range(n)]) for _ in range(b))
    return vals[int(0.025 * b)], vals[int(0.975 * b)]


def main():
    # ---- AUROC table ----
    a = [r for r in rows("auroc_gate_metric.csv") if r.get("auc_gid")]
    gid = [float(r["auc_gid"]) for r in a]
    cg = [float(r["center_gauss"]) for r in a]
    d = [g - c for g, c in zip(gid, cg)]
    chk(len(a) == 8, "8 DAVIS sequences (got %d)" % len(a))
    chk(abs(statistics.mean(gid) - 0.6171) < 5e-4, "AUROC mean = 0.6171 (got %.4f)" % statistics.mean(gid))
    chk(abs(statistics.mean(cg) - 0.9144) < 5e-4, "prior mean = 0.9144 (got %.4f)" % statistics.mean(cg))
    chk(abs(statistics.mean(d) + 0.2973) < 5e-4, "paired diff = -0.2973 (got %.4f)" % statistics.mean(d))
    lo, hi = boot_ci(d)
    chk(lo < statistics.mean(d) < hi, "paired-diff CI brackets the mean")
    chk(abs(lo + 0.337) < 0.01 and abs(hi + 0.252) < 0.01, "paired-diff 95%% CI ~ [-0.337, -0.252] (got [%.3f, %.3f])" % (lo, hi))

    # ---- video-level table ----
    m = [r for r in rows("metrics_all.csv") if (r.get("video") or "").strip()]
    chk(len(m) == 24, "24 scored videos = 8 sequences x 3 arms (got %d)" % len(m))
    per = {}
    for r in m:
        per.setdefault(r["seq"], {})[r["video"]] = (float(r["ID_S"]), float(r["Sem_T_target"]))
    seqs = [s for s in per if {"b0", "gate", "center"} <= set(per[s])]
    chk(len(seqs) == 8, "all 8 sequences have three arms")
    b0 = [per[s]["b0"][0] for s in seqs]
    ga = [per[s]["gate"][0] for s in seqs]
    ce = [per[s]["center"][0] for s in seqs]
    chk(abs(statistics.mean(b0) - 0.462) < 1e-3, "ID-S B0 mean = 0.462")
    chk(abs(statistics.mean(ga) - 0.859) < 1e-3, "ID-S gate mean = 0.859")
    chk(abs(statistics.mean(ce) - 0.786) < 1e-3, "ID-S centre mean = 0.786")
    gain = [g - c for g, c in zip(ga, ce)]
    chk(sum(1 for x in gain if x > 0) == 7, "gate beats centre on 7/8 sequences")
    chk(abs(statistics.mean(gain) - 0.073) < 2e-3, "gate - centre = +0.073 (got %+.4f)" % statistics.mean(gain))

    # ---- sweep ----
    s = [r for r in rows("sweep_agg.csv") if r.get("auroc")]
    chk(len(s) == 108, "108-cell sweep (got %d)" % len(s))
    chk(abs(max(float(r["auroc"]) for r in s) - 0.8603) < 5e-4, "best sweep cell = 0.8603")
    frozen = [float(r["auroc"]) for r in s
              if int(r["layer"]) == 2 and int(r["ref_frame"]) == 0 and r["head_agg"] == "mean"]
    chk(abs(statistics.mean(frozen) - 0.5974) < 1e-3, "frozen-protocol cell mean = 0.5974")

    # ---- alpha sweep ----
    al = [r for r in rows("alpha_summary.csv") if (r.get("video") or "").strip()]
    chk(len(al) == 12, "alpha sweep 3 sequences x 4 arms (got %d)" % len(al))

    # ---- control arms ----
    ctl = 0
    for s_name in ("camel", "dog", "flamingo"):
        p = os.path.join(DATA, "metrics_control_%s.csv" % s_name)
        if os.path.exists(p):
            with open(p, encoding="utf-8-sig") as f:
                ctl += len([r for r in csv.DictReader(f) if (r.get("video") or "").strip()])
    chk(ctl == 18, "control arms: 3 sequences x 6 arms (got %d)" % ctl)

    # ---- CI table consistency ----
    ci = {r["quantity"]: r for r in rows("confidence_intervals.csv")}
    chk(abs(float(ci["AUROC(g_id)"]["ci_lo"]) - 0.583) < 5e-3, "AUROC CI lower ~0.583")
    chk(abs(float(ci["ID-S gate - centre"]["ci_hi"]) - 0.116) < 5e-3, "gate-centre CI upper ~0.116")

    # ---- sensitivity ----
    sen = [r for r in rows("sensitivity_variants.csv") if r.get("variant")]
    chk(len(sen) == 4, "4 sensitivity variants")
    chk(abs(float(sen[0]["mean_auroc"]) - 0.6171) < 5e-4, "sensitivity baseline = 0.6171")

    # ---- sign test and Wilcoxon on gate - centre ----
    from math import comb
    k = sum(1 for x in gain if x > 0); n = len(gain)
    p1 = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    chk(abs(p1 - 0.035) < 1e-3 and abs(2 * p1 - 0.070) < 1e-3, "sign test 7/8: one-sided p = 0.035, two-sided p = 0.070")
    ranks = sorted(range(n), key=lambda i: abs(gain[i]))
    wminus = sum(r + 1 for r, i in enumerate(ranks) if gain[i] < 0)
    cnt = sum(1 for m_ in range(2 ** n) if sum(r + 1 for r in range(n) if m_ >> r & 1) <= wminus)
    chk(wminus == 1 and abs(2 * cnt / 2 ** n - 0.016) < 1e-3, "exact Wilcoxon W- = %d, two-sided p = %.4f" % (wminus, 2 * cnt / 2 ** n))

    # ---- revision: prior tracks subject position (Table 14, Fig. 11a) ----
    pp = rows(os.path.join("posthoc", "prior_position.csv"))
    xo = [float(r["centroid_offset_px"]) for r in pp]; yo = [float(r["auroc_centered_prior"]) for r in pp]
    mx, my = statistics.mean(xo), statistics.mean(yo)
    sxy = sum((a - mx) * (b - my) for a, b in zip(xo, yo)); sxx = sum((a - mx) ** 2 for a in xo); syy = sum((b - my) ** 2 for b in yo)
    r_ = sxy / (sxx * syy) ** 0.5
    chk(abs(r_ + 0.987) < 1e-3, "prior AUROC vs offset: r = -0.987 (got %.3f)" % r_)
    chk(abs(sxy / sxx + 0.011) < 1e-3, "slope -0.011 AUROC per px (got %.4f)" % (sxy / sxx))

    # ---- revision: net change by arm (Table 16, Fig. 12) ----
    nc = rows(os.path.join("posthoc", "netchange_A.csv"))
    per_seq = {}
    for r in nc:
        per_seq.setdefault(r["arm"], {}).setdefault(r["seq"], []).append(float(r["net"]))
    netm = {a: statistics.mean(statistics.mean(v) for v in d.values()) for a, d in per_seq.items()}
    chk(abs(netm["B0"] - 15.7) < 0.05 and abs(netm["gate"] - 1.6) < 0.05 and abs(netm["centre"] - 3.6) < 0.05,
        "net change B0 / gate / centre = 15.7 / 1.6 / 3.6 (got %.2f / %.2f / %.2f)" % (netm["B0"], netm["gate"], netm["centre"]))

    # ---- revision: ground-truth mask on camel, same machine and inversion (Table 12) ----
    r2 = {(r["seq"], r["arm"], r["seed"]): r for r in rows(os.path.join("posthoc", "r2_metrics.csv"))}
    m6 = {(r["seq"], r["arm"]): r for r in rows(os.path.join("posthoc", "m56_ids.csv"))}
    d6 = float(m6[("camel", "m6_gtmask")]["ID_S"]) - float(r2[("camel", "B0", "orig")]["ID-S"])
    chk(abs(d6 - 0.160) < 1e-3, "M6 - B0 on camel = +0.160 (got %+.3f)" % d6)

    # ---- revision: second backbone (Table 13) ----
    w = {(r["set"], r["sigma"], r["layer"], r["readout"]): r for r in rows(os.path.join("wan", "SUMMARY_cells.csv"))}
    sel = w[("main", "0.7", "6", "R2_text_C")]
    chk(abs(float(sel["mean_auroc"]) - 0.936) < 1e-3, "Wan2.1 text cross-attention, centered set = 0.936")
    selo = w[("offcentre", "0.7", "6", "R2_text_C")]
    chk(abs(float(selo["mean_auroc"]) - 0.778) < 1e-3 and abs(float(selo["mean_prior"]) - 0.603) < 1e-3,
        "Wan2.1 off-center: 0.778 vs prior 0.603")
    txt = open(os.path.join(DATA, "wan", "SUMMARY.txt"), encoding="utf-8").read()
    chk("PRIMARY R1_mass_U L2+3 sigma0.9: AUROC 0.3308" in txt, "Wan2.1 frozen primary cell (first-frame mass) = 0.331")

    print()
    if fails:
        print("RESULT: %d CHECK(S) FAILED" % len(fails))
        return 1
    print("RESULT: ALL NUMBERS VERIFIED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
