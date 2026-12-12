"""FADE instrumentation: hooks in BOTH patched_forward sites of opt_guiders_cogvideo.py, plus layer ids on the 42 blocks.

Patching only the first site gives CAPTURED=0; both sites are needed to get CAPTURED=8.
This version patches both sites, prints exceptions, and stores half-precision copies.

Usage (inside the FADE directory):
    python patch_fade_saig.py --check   # check the anchors only
    python patch_fade_saig.py           # apply (backs up first, idempotent)

Success:
    - the script prints PATCH1_OK_2SITES and PATCH2_OK
    - one edit.py run logs CAPTURED 8
"""
import argparse
import os
import shutil

P1 = "<FADE>/diffusion_core/guiders/opt_guiders_cogvideo.py"
P2 = "<FADE>/edit.py"
ANCHOR = "hidden_states = F.scaled_dot_product_attention("

SNIPPET = """{ind}try:
{ind}    if getattr(self, '_saig_layer', None) in (2, 3, 4):
{ind}        SAIG_SINK.append((self._saig_layer,
{ind}                            query.detach().cpu().half(),
{ind}                            key.detach().cpu().half()))
{ind}except Exception as _e:
{ind}    print('SAIG_ERR', type(_e).__name__, str(_e)[:100], flush=True)
"""


def patch1(path, check_only=False):
    s = open(path, encoding="utf-8").read()
    if "SAIG_SINK" in s:
        return "PATCH1_SKIP_ALREADY", s
    lines = s.split("\n")
    out, hits = [], 0
    for ln in lines:
        if ln.strip().startswith("hidden_states = F.scaled_dot_product_attention(") or \
           ln.strip().startswith("hidden_states = F.scaled_dot_product_attention ("):
            ind = ln[: len(ln) - len(ln.lstrip())]
            out.append(SNIPPET.format(ind=ind).rstrip("\n"))
            hits += 1
        out.append(ln)
    if hits == 0:
        return "ANCHOR_MISSING", s
    body = "SAIG_SINK = []\n\n" + "\n".join(out)
    return ("CHECK_OK sites=%d" if check_only else "PATCH1_OK_2SITES sites=%d") % hits, body


def patch2(path, check_only=False):
    e = open(path, encoding="utf-8").read()
    if "_saig_layer" in e:
        return "PATCH2_SKIP_ALREADY", e
    key = "pipe.enable_model_cpu_offload()"
    if key not in e:
        return "ANCHOR2_MISSING", e
    i = e.index(key) + len(key)
    add = ("\n    for _i, _b in enumerate(pipe.transformer.transformer_blocks):"
           "\n        try:"
           "\n            _b.attn1._saig_layer = _i"
           "\n        except Exception:"
           "\n            pass")
    return ("CHECK2_OK" if check_only else "PATCH2_OK"), e[:i] + add + e[i:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--p1", default=P1)
    ap.add_argument("--p2", default=P2)
    a = ap.parse_args()
    for p in (a.p1, a.p2):
        if not os.path.exists(p):
            print("NO_FILE", p)
            return 2

    m1, n1 = patch1(a.p1, a.check)
    m2, n2 = patch2(a.p2, a.check)
    print(m1)
    print(m2)
    if a.check:
        return 0
    if m1 == "ANCHOR_MISSING" or m2 == "ANCHOR2_MISSING":
        return 3
    for p in (a.p1, a.p2):
        bak = p + ".bak_saig"
        if not os.path.exists(bak):
            shutil.copy2(p, bak)
            print("BACKUP", bak)
    open(a.p1, "w", encoding="utf-8").write(n1)
    open(a.p2, "w", encoding="utf-8").write(n2)
    print("VERIFY_SINK", open(a.p1, encoding="utf-8").read().count("SAIG_SINK.append"))
    print("VERIFY_TAG", open(a.p2, encoding="utf-8").read().count("_saig_layer"))
    print("RESULT: PATCH_V2_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
