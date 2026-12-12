"""Aggregate FREEZE_v3 results. python wan_summary.py /workspace/saig_wan/out"""
import csv, glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FZ = json.load(open(os.path.join(HERE, "FREEZE_v3.json")))
D = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(D, "*.csv"))):
    if os.path.basename(f).startswith("SUMMARY"): continue
    rows += list(csv.DictReader(open(f)))
for r in rows:
    for k in ("auroc", "prior", "margin", "iou_meanthr", "iou_prior", "sigma"): r[k] = float(r[k])
S = FZ["sets"]; have = {r["seq"] for r in rows}
miss = [s for s in S["main"] + S["offcentre"] if s not in have]
print("sequences present:", len(have), "missing:", miss)


def boot(v, B=20000, seed=20261121):
    v = np.asarray(v, float); rng = np.random.default_rng(seed)
    b = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def cells(setname):
    d = {}
    for r in rows:
        if r["set"] == setname: d.setdefault((r["sigma"], r["layer"], r["readout"]), []).append(r)
    out = []
    for k, rs in d.items():
        out.append(dict(sigma=k[0], layer=k[1], readout=k[2], n=len(rs),
                        auroc=np.mean([x["auroc"] for x in rs]), prior=np.mean([x["prior"] for x in rs]),
                        margin=np.mean([x["margin"] for x in rs]), iou=np.mean([x["iou_meanthr"] for x in rs]),
                        iou_prior=np.mean([x["iou_prior"] for x in rs]), margins=[x["margin"] for x in rs]))
    return out


main, off = cells("main"), cells("offcentre")
with open(os.path.join(D, "SUMMARY_cells.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["set", "sigma", "layer", "readout", "n", "mean_auroc", "mean_prior", "mean_margin", "mean_iou_meanthr", "mean_iou_prior"])
    for nm, cs in (("main", main), ("offcentre", off)):
        for c in sorted(cs, key=lambda c: -c["auroc"]):
            w.writerow([nm, c["sigma"], c["layer"], c["readout"], c["n"], round(c["auroc"], 4), round(c["prior"], 4), round(c["margin"], 4), round(c["iou"], 4), round(c["iou_prior"], 4)])

for nm, cs in (("main", main), ("offcentre", off)):
    if not cs: continue
    print("\n[%s] cells %d | centred prior mean AUROC %.4f | cells with mean AUROC > prior: %d | cells with margin >= +0.05: %d"
          % (nm, len(cs), cs[0]["prior"], sum(c["margin"] > 0 for c in cs), sum(c["margin"] >= 0.05 for c in cs)))
    p = [c for c in cs if c["sigma"] == 0.9 and c["layer"] == "2+3" and c["readout"] == "R1_mass_U"]
    if p:
        m, lo, hi = boot(p[0]["margins"])
        print("  PRIMARY R1_mass_U L2+3 sigma0.9: AUROC %.4f  margin %+.4f [%+.4f, %+.4f]  IoU %.3f vs prior %.3f" % (p[0]["auroc"], m, lo, hi, p[0]["iou"], p[0]["iou_prior"]))
    for ro in ("R1_mass_U", "R1_mass_C", "R2_text_C"):
        b = max((c for c in cs if c["readout"] == ro), key=lambda c: c["auroc"])
        print("  best %-10s sigma %.1f L%-3s AUROC %.4f margin %+.4f IoU %.3f" % (ro, b["sigma"], b["layer"], b["auroc"], b["margin"], b["iou"]))
    for ro in ("R1_mass_U", "R2_text_C"):
        for sg in FZ["where"]["sigmas"]:
            band = []
            for a, z in ((0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30)):
                v = [c["auroc"] for c in cs if c["readout"] == ro and c["sigma"] == sg and c["layer"] != "2+3" and a <= int(c["layer"]) < z]
                band.append("%d-%d %.3f" % (a, z - 1, np.mean(v)))
            print("  bands %-10s sigma %.1f: %s" % (ro, sg, " | ".join(band)))

if main:
    best = max(main, key=lambda c: c["auroc"])
    pm = best["auroc"] >= 0.75 and best["margin"] >= 0.05
    m, lo, hi = boot(best["margins"])
    print("\nSELECTED (main): sigma %.1f L%s %s AUROC %.4f margin %+.4f [%+.4f, %+.4f] pass_main=%s" % (best["sigma"], best["layer"], best["readout"], best["auroc"], m, lo, hi, pm))
    conf = [c for c in off if (c["sigma"], c["layer"], c["readout"]) == (best["sigma"], best["layer"], best["readout"])]
    if conf:
        c = conf[0]; m2, lo2, hi2 = boot(c["margins"])
        pc = c["auroc"] >= 0.75 and c["margin"] >= 0.05
        print("CONFIRM (off-centre): AUROC %.4f margin %+.4f [%+.4f, %+.4f] pass=%s" % (c["auroc"], m2, lo2, hi2, pc))
        print("OUTCOME", "B" if (pm and pc) else "A")
