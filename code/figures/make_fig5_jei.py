"""Fig. 5 for JEI: re-labels the qualitative grid (US spelling, 8.5-pt labels at 6.5 in print width).
The 12 photo panels are cut unchanged from the lossless Fig5.tif (the earlier lossless figure export) and only rescaled to fit
6.5 in at 450 ppi. Usage: python make_fig5_jei.py Fig5.tif OUTDIR"""
import sys, os
from PIL import Image, ImageDraw, ImageFont
SRC, OUT = sys.argv[1], sys.argv[2]
src = Image.open(SRC).convert("RGB")
COLS = [(320, 1569), (1582, 2832), (2845, 4095)]
ROWS = [(218, 1038), (1049, 1869), (1880, 2699), (2710, 3530)]
PPI = 450; W = int(6.5 * PPI)
pt = lambda p: round(p * PPI / 72)
LAB, GAP, HEAD = int(0.56 * PPI), int(0.04 * PPI), int(0.26 * PPI)
pw = (W - LAB - 2 * GAP) // 3
ph = round(pw * (ROWS[0][1] - ROWS[0][0] + 1) / (COLS[0][1] - COLS[0][0] + 1))
H = HEAD + 4 * ph + 3 * GAP
canvas = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(canvas)
fb = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", pt(8.5))
fr = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", pt(8.5))
heads = ["B0 (external mask)", "B1-gate (SAIG)", "B1-center (prior)"]
names = ["camel", "dog", "goat", "elephant"]
for j, (c0, c1) in enumerate(COLS):
    x = LAB + j * (pw + GAP)
    d.text((x + pw / 2, HEAD / 2), heads[j], font=fb, fill="black", anchor="mm")
    for i, (r0, r1) in enumerate(ROWS):
        y = HEAD + i * (ph + GAP)
        canvas.paste(src.crop((c0, r0, c1 + 1, r1 + 1)).resize((pw, ph), Image.LANCZOS), (x, y))
for i, n in enumerate(names):
    y = HEAD + i * (ph + GAP) + ph / 2
    d.text((LAB - pt(4), y), n, font=fr, fill="black", anchor="rm")
os.makedirs(OUT, exist_ok=True)
canvas.save(os.path.join(OUT, "Fig5.pdf"), "PDF", resolution=PPI, quality=95)
canvas.resize((W // 3, H // 3)).save(os.path.join(OUT, "Fig5_check.png"))
print("Fig5", W, "x", H, "px =", round(W / PPI, 3), "x", round(H / PPI, 3), "in;", os.path.getsize(os.path.join(OUT, "Fig5.pdf")), "bytes")
