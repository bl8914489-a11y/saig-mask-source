"""g_id (13,1350) -> 60x90 gate map; identical to gid_to_map in code/gid/build_gate_masks.py."""
import sys, numpy as np
TPF, GH, GW, MH, MW = 1350, 30, 45, 60, 90
g = np.load(sys.argv[1])
assert g.ndim == 2 and g.shape[1] == TPF, g.shape
m = g.mean(axis=0).reshape(GH, GW)
m = np.repeat(np.repeat(m, MH // GH, axis=0), MW // GW, axis=1)
lo, hi = float(m.min()), float(m.max())
m = ((m - lo) / max(hi - lo, 1e-8)).astype(np.float32)
np.save(sys.argv[2], m)
print("GIDMAP", sys.argv[2], m.shape, m.min(), m.mean(), m.max())
