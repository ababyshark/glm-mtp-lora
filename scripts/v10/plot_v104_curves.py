#!/usr/bin/env python3
"""V10.5 训练曲线图（Pillow 手绘，无 matplotlib 依赖）。
数据: deploy/v104_steps_merged.txt — step loss steptime gnorm c0/c1/c2/c3/c4
输出: deploy/v104_train_curves.png — 上:loss+MA5, 下:cacc0+Σcacc+MA5, cp30 边界标注
"""
import sys
from PIL import Image, ImageDraw, ImageFont

SRC = r"D:\GLM-5.3-Flash-Work\code\glm-mtp-lora\deploy\v104_steps_merged.txt"
OUT = r"D:\GLM-5.3-Flash-Work\code\glm-mtp-lora\deploy\v104_train_curves.png"

rows = []
for ln in open(SRC, encoding="utf-8-sig"):
    p = ln.split()
    if len(p) != 5:
        continue
    step, loss, st, gn = int(p[0]), float(p[1]), float(p[2]), float(p[3])
    cacc = [float(x) for x in p[4].split("/")]
    rows.append((step, loss, st, gn, cacc))

def ma(xs, w=5):
    out = []
    for i in range(len(xs)):
        lo = max(0, i - w + 1)
        out.append(sum(xs[lo:i + 1]) / (i + 1 - lo))
    return out

steps = [r[0] for r in rows]
loss = [r[1] for r in rows]
c0 = [r[4][0] for r in rows]
csum = [sum(r[4]) for r in rows]
ma_loss = ma(loss); ma_c0 = ma(c0); ma_csum = ma(csum)
N = len(rows)

W, H = 1180, 860
M = 64  # left margin
img = Image.new("RGB", (W, H), "white")
d = ImageDraw.Draw(img)
try:
    ft = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 15)
    ftb = ImageFont.truetype(r"C:\Windows\Fonts\consola.ttf", 17)
    fc = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 16)
    fcb = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 19)
    fcs = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 13)
except Exception:
    ft = ftb = fc = fcb = fcs = ImageFont.load_default()

BLUE, ORANGE, GREEN, RED, GRAY = "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#999999"

def panel(y0, y1, data_series, title, ylabel, yfmt="{:.1f}"):
    """data_series: list of (xs, ys, color, label, width, is_ma)"""
    x0, x1 = M, W - 24
    allv = [v for ds in data_series for v in ds[1]]
    lo, hi = min(allv), max(allv)
    pad = (hi - lo) * 0.08 or 1
    lo, hi = lo - pad, hi + pad
    def X(s): return x0 + (s - steps[0]) / max(1, steps[-1] - steps[0]) * (x1 - x0)
    def Y(v): return y1 - 26 - (v - lo) / (hi - lo) * (y1 - 26 - y0 - 34)
    # frame + grid
    for i in range(5):
        gy = y0 + 34 + i * (y1 - 60 - y0 - 34 + 26) / 4
        gv = hi - i * (hi - lo) / 4
        d.line([(x0, gy), (x1, gy)], fill="#e8e8e8", width=1)
        d.text((x0 - 52, gy - 8), yfmt.format(gv), font=ft, fill="#444")
    for s in range(0, N + 1, 10):
        if steps[0] <= s <= steps[-1]:
            d.line([(X(s), y0 + 34), (X(s), y1 - 26)], fill="#f0f0f0", width=1)
            d.text((X(s) - 8, y1 - 22), str(s), font=ft, fill="#444")
    d.line([(x0, y0 + 34), (x0, y1 - 26)], fill="#888", width=1)
    d.line([(x0, y1 - 26), (x1, y1 - 26)], fill="#888", width=1)
    d.text((x0 + 4, y0 + 6), title, font=fcb, fill="#222")
    d.text((12, (y0 + y1) // 2 - 30), ylabel, font=fc, fill="#222")
    # cp30 boundary
    bx = X(30.5)
    d.line([(bx, y0 + 30), (bx, y1 - 26)], fill="#c33", width=2)
    # series
    for xs_, ys_, col, lab, wdt, is_ma in data_series:
        pts = [(X(s), Y(v)) for s, v in zip(xs_, ys_)]
        if is_ma:
            d.line(pts, fill=col, width=wdt)
        else:
            d.line(pts, fill=col, width=wdt)
            r = 2
            for p in pts:
                d.ellipse([p[0]-r, p[1]-r, p[0]+r, p[1]+r], fill=col)
    return X(30.5), (lo, hi)

# ---- panel 1: loss ----
bx1, _ = panel(40, 400, [
    (steps, loss, BLUE, "loss", 2, False),
    (steps, ma_loss, RED, "loss MA5", 3, True),
], "V10.5 MTP-LoRA 训练曲线 (cp30 续跑合并, steps 1-56, 357s/步)", "loss\n(chain-CE)", "{:.1f}")
d.text((bx1 + 6, 60), "cp30 恢复点", font=fcs, fill="#c33")
lx = M + 20
for col, lab in [(BLUE, "loss(逐步)"), (RED, "MA5")]:
    d.line([(lx, 388), (lx + 26, 388)], fill=col, width=3)
    d.text((lx + 32, 380), lab, font=fcs, fill="#333")
    lx += 150

# ---- panel 2: cacc ----
bx2, _ = panel(430, 790, [
    (steps, c0, GREEN, "cacc[0]", 2, False),
    (steps, ma_c0, "#0a5", "cacc[0] MA5", 3, True),
    (steps, csum, ORANGE, "Σcacc (K̄代理)", 2, False),
    (steps, ma_csum, "#a50", "Σcacc MA5", 3, True),
], "接受率 cacc — 首位接受 / 链接受总和", "cacc", "{:.1f}")
d.text((bx2 + 6, 450), "cp30 恢复点", font=fcs, fill="#c33")
lx = M + 20
for col, lab in [(GREEN, "cacc[0](逐步)"), ("#0a5", "cacc[0] MA5"), (ORANGE, "Σcacc(逐步)"), ("#a50", "Σcacc MA5")]:
    d.line([(lx, 778), (lx + 26, 778)], fill=col, width=3)
    d.text((lx + 32, 770), lab, font=fcs, fill="#333")
    lx += 170

# ---- footer stats ----
seg = lambda a, b: slice(a - 1, b)
t1 = f"原跑 1-30: loss均{sum(loss[seg(1,30)])/30:.2f} cacc0均{sum(c0[seg(1,30)])/30:.3f} Σ均{sum(csum[seg(1,30)])/30:.2f}"
t2 = f"续跑 31-{N}: loss均{sum(loss[seg(31,N)])/(N-30):.2f} cacc0均{sum(c0[seg(31,N)])/(N-30):.3f} Σ均{sum(csum[seg(31,N)])/(N-30):.2f}"
d.text((M + 4, 806), t1 + "   |   " + t2, font=fc, fill="#222")
d.text((M + 4, 832), "数据: v104_train_95.log(1-30) + v104_train_95_resume30.log(31-56) | 判读原则: 看带不看步(窗口难度方差 >> 学习增量)", font=fcs, fill="#777")

img.save(OUT)
print("saved", OUT, f"{N} steps")
