"""Sequence-paired percentile bootstrap used for the intervals in Tables 5, 7 and 7(b).
Re-implementation written during revision (see README): B = 20,000, seed 20261121, legacy NumPy RNG
(np.random.seed + randint), resampling sequences with replacement and taking the 2.5/97.5 percentiles of the mean.
Input: a CSV with one row per sequence and one numeric column per quantity; paired differences are given as
extra arguments a-b. Usage: python bootstrap_ci.py table_values.csv [colA-colB ...]"""
import csv, sys
import numpy as np

def boot(x, seed=20261121, B=20000):
    x = np.asarray(x, float); n = len(x)
    np.random.seed(seed); idx = np.random.randint(0, n, (B, n))
    m = x[idx].mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    cols = [c for c in rows[0] if c != "seq"]
    data = {c: [float(r[c]) for r in rows] for c in cols}
    for c in cols:
        m, lo, hi = boot(data[c]); print(f"{c:>28s}  mean {m:.3f}  [{lo:.3f}, {hi:.3f}]")
    for spec in sys.argv[2:]:
        a, b = spec.split("-", 1); d = np.subtract(data[a], data[b])
        m, lo, hi = boot(d); print(f"{spec:>28s}  mean {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]  n>0: {(d > 0).sum()}/{len(d)}")

if __name__ == "__main__":
    main()
