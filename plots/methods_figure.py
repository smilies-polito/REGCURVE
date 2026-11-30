"""Methods overview figure for the GRETA paper: one full-width strip (SCITEPRESS text width 6.221 in),
drawings only (details in the caption). Stdlib only. Usage: python3 methods_figure.py OUT.svg
"""
import math
import random
import re
import sys

W, H = 448.0, 138.0            # pt; 448 pt = 6.221 in
E, P, D = "#b23a3a", "#b07a12", "#2b5fa6"
MC = {"E": E, "P": P, "D": D}
INK, GREY, LIGHT = "#222222", "#8c8c8c", "#d9d9d9"
FONT = "Helvetica, Arial, sans-serif"
PANELS = [(0, 80), (80, 170), (170, 262), (262, 356), (356, 448)]      # x ranges
rng = random.Random(3)
out = []


def add(s):
    out.append(s)


def rich(s):
    """'_{x}' subscript, '^{x}' superscript, '*x*' italic -> tspans (not nested)."""
    res = []
    for p in re.split(r"(_\{[^}]*\}|\^\{[^}]*\}|\*[^*]+\*)", s):
        if not p:
            continue
        esc = p.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if p.startswith("_{"):
            res.append(f'<tspan dy="1.6" font-size="72%">{esc[2:-1]}</tspan><tspan dy="-1.6"> </tspan>')
        elif p.startswith("^{"):
            res.append(f'<tspan dy="-2.4" font-size="72%">{esc[2:-1]}</tspan><tspan dy="2.4"> </tspan>')
        elif p.startswith("*"):
            res.append(f'<tspan font-style="italic">{esc[1:-1]}</tspan>')
        else:
            res.append(esc)
    return "".join(res)


def text(x, y, s, size=6, fill=INK, anchor="start", weight="normal", rot=None, style="normal"):
    tr = f' transform="rotate({rot} {x:.2f} {y:.2f})"' if rot else ""
    add(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
        f'font-weight="{weight}" font-style="{style}"{tr}>{rich(s)}</text>')


def line(x1, y1, x2, y2, stroke=INK, w=0.6, dash=None, marker=None, opacity=1.0):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    add(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" '
        f'stroke-width="{w}" opacity="{opacity:.3f}"{d}{m}/>')


def path(pts, stroke=INK, w=1.0, fill="none", marker=None, opacity=1.0, dash=None, close=False):
    d = "M" + " L".join(f"{x:.2f},{y:.2f}" for x, y in pts) + (" Z" if close else "")
    m = f' marker-end="url(#{marker})"' if marker else ""
    da = f' stroke-dasharray="{dash}"' if dash else ""
    add(f'<path d="{d}" stroke="{stroke}" stroke-width="{w}" fill="{fill}" stroke-linejoin="round" '
        f'stroke-linecap="round" opacity="{opacity:.3f}"{m}{da}/>')


def rect(x, y, w, h, fill="none", stroke="none", sw=0.5, opacity=1.0, rx=0):
    add(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" rx="{rx}" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="{sw}" opacity="{opacity:.3f}"/>')


def circle(x, y, r, fill=INK, opacity=1.0, stroke="none", sw=0.4):
    add(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r:.2f}" fill="{fill}" opacity="{opacity:.3f}" '
        f'stroke="{stroke}" stroke-width="{sw}"/>')


def sig(u, c, s):
    return 1 / (1 + math.exp(-(u - c) / s))


TITLE_X = (27.54, 86.34, 176.62, 271.42, 380.95)      # titles centred over their panels


def header(k, letter, title):
    text(TITLE_X[k], 7.5, f"{letter}. {title}", size=7, weight="bold")


def centre(k):
    return (PANELS[k][0] + PANELS[k][1]) / 2


def axes(x0, y0, x1, y1, xl=None, yl=None):
    """y axis from (x0, y1) up to y0, x axis from (x0, y1) right to x1."""
    line(x0, y1, x0, y0, w=0.5, marker="ah")
    line(x0, y1, x1, y1, w=0.5, marker="ah")
    if xl:
        text(x1 + 1.5, y1 + 2, xl, size=6, style="italic")
    if yl:
        text(x0 - 2, y0 + 3, yl, size=6, anchor="end", style="italic")


def bspline(t):
    """Cubic B-spline of unit knot spacing centred at 0."""
    t = abs(t)
    return (2 / 3 - t * t + t ** 3 / 2) if t < 1 else ((2 - t) ** 3 / 6 if t < 2 else 0.0)


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W / 72:.3f}in" height="{H / 72:.3f}in" '
    f'viewBox="0 0 {W:g} {H:g}" font-family="{FONT}">')
add('<defs><marker id="ah" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto">'
    f'<path d="M0,0 L6,3 L0,6 z" fill="{INK}"/></marker>'
    '<marker id="ahb" style="overflow:visible" refX="0" refY="0" orient="auto-start-reverse" '
    'markerWidth="0.9" markerHeight="0.9" viewBox="0 0 1 1" preserveAspectRatio="xMidYMid">'
    '<path transform="scale(0.7)" d="m -0.21114562,-4.1055728 6.42229122,3.21114561 a 1,1 90 0 1 0,1.78885438 '
    'L -0.21114562,4.1055728 A 1.236068,1.236068 31.717474 0 1 -2,3 v -6 a 1.236068,1.236068 148.28253 0 1 '
    '1.78885438,-1.1055728 z" style="fill:context-stroke;fill-rule:evenodd;stroke:none"/></marker></defs>')
rect(0, 0, W, H, fill="white")
for xs in [p[1] for p in PANELS[:-1]]:
    line(xs, 14, xs, H - 4, stroke=LIGHT, w=0.5)

# ---------------- a  Input ----------------
header(0, "a", "Input")
cx = centre(0)
mw, gap, mh = 19, 4, 40
mx0 = cx - (3 * mw + 2 * gap) / 2 + 3
for k, (lab, dens) in enumerate([("E", 0.75), ("P", 0.28), ("D", 0.5)]):
    mx = mx0 + k * (mw + gap)
    text(mx + mw / 2, 18, lab, size=7, fill=MC[lab], anchor="middle", weight="bold")
    nr, nc = 11, 5
    for i in range(nr):
        for j in range(nc):
            if rng.random() < dens:
                rect(mx + j * mw / nc, 21 + i * mh / nr, mw / nc, mh / nr, fill=MC[lab], opacity=0.25 + 0.7 * rng.random())
    rect(mx, 21, mw, mh, stroke=GREY, sw=0.4)
text(mx0 - 3, 21 + mh / 2, "cells", size=5.5, fill=GREY, anchor="middle", rot=-90)
text(mx0 + (3 * mw + 2 * gap) / 2, 21 + mh + 7, "genes", size=5.5, fill=GREY, anchor="middle")
ty, tss = 112, cx + 2
line(cx - 36, ty, cx + 36, ty, stroke=GREY, w=0.6)
rect(tss + 2, ty - 1.2, 22, 2.4, fill="#bdbdbd")
path([(tss + 2, ty - 1.2), (tss + 2, ty - 7), (tss + 8, ty - 7)], w=0.5, marker="ah")
rect(tss - 2.5, ty - 6, 5, 6, fill=P)
for px, wgt in [(cx - 31, 1.1), (cx - 18, 0.5), (cx + 31, 0.8)]:
    rect(px - 2, ty - 4.5, 4, 4.5, fill=D)
    hgt = 16 if abs(px - tss) > 25 else 11
    add(f'<path d="M{px:.2f},{ty - 5:.2f} Q{(px + tss) / 2:.2f},{ty - 5 - hgt:.2f} {tss:.2f},{ty - 6.5:.2f}" '
        f'stroke="{D}" stroke-width="{wgt}" fill="none" opacity="0.85"/>')
text(tss, ty + 7.5, "promoter", size=5.5, fill=P, anchor="middle")
text(cx - 25, ty + 7.5, "distal", size=5.5, fill=D, anchor="middle")
text(cx, 88, "co-accessible, ≤ 250 kb", size=5.5, fill=D, anchor="middle")

# ---------------- b  TI and lineage domain ----------------
header(1, "b", "TI and lineage domain")
cx = centre(1)
root, fork = (cx - 38, 38), (cx - 12, 38)
ends = [(cx + 38, 19), (cx + 38, 38), (cx + 38, 57)]
for k, end in enumerate(ends):
    path([fork, end], stroke=(INK if k == 0 else LIGHT), w=(1.6 if k == 0 else 1.2), opacity=0.9)
path([root, fork], stroke=INK, w=1.6)
for _ in range(70):                                  # cells; shade = membership to the highlighted lineage
    b, t = rng.randrange(4), rng.random()
    if b == 3:
        x, y, w = root[0] + t * (fork[0] - root[0]), root[1], 0.33 + 0.1 * rng.random()
    else:
        x, y = fork[0] + t * (ends[b][0] - fork[0]), fork[1] + t * (ends[b][1] - fork[1])
        w = (0.4 + 0.6 * t) if b == 0 else max(0.0, 0.3 - 0.45 * t)
    x, y = x + rng.uniform(-1.5, 1.5), y + rng.uniform(-2.2, 2.2)
    if w < 0.033:                                    # below alpha * max membership: excluded
        circle(x, y, 1.1, fill="white", stroke=GREY, sw=0.35)
    else:
        circle(x, y, 1.2, fill=INK, opacity=0.15 + 0.85 * min(1, w))
text(root[0] - 1, root[1] - 4, "root", size=5.5, fill=GREY)
text(ends[0][0] + 1.5, ends[0][1] + 2, "*l*", size=6.5)
ax0, ax1, yt, yu = cx - 32, cx + 36, 80, 120
line(ax0, yt, ax1, yt, w=0.5, marker="ah")
line(ax0, yu, ax1, yu, w=0.5, marker="ah")
text(ax0 - 3, yt + 2, "*τ*", size=6.5, anchor="end")
text(ax0 - 3, yu + 2, "*u*_{l}", size=6.5, anchor="end")
text(ax0, yu + 7.5, "0", size=5.5, anchor="middle", fill=GREY)
text(ax1 - 4, yu + 7.5, "1", size=5.5, anchor="middle", fill=GREY)
taus = [0.04, 0.16, 0.45, 0.6, 0.67, 0.73, 0.79, 0.85, 0.9, 0.96]
wts = [0.45, 0.6, 0.8, 1.0, 0.7, 0.95, 0.55, 1.0, 0.8, 0.65]
tot, cum = sum(wts), 0.0
for t_, w_ in zip(taus, wts):
    xt = ax0 + 2 + t_ * (ax1 - ax0 - 8)
    xu = ax0 + (cum + w_ / 2) / tot * (ax1 - ax0 - 4)
    cum += w_
    line(xt, yt + 1.5, xu, yu - 1.5, stroke=GREY, w=0.45, opacity=0.8)
    circle(xt, yt, 0.8 + 0.9 * w_, fill=INK, opacity=0.3 + 0.7 * w_)
    circle(xu, yu, 0.8 + 0.9 * w_, fill=INK, opacity=0.3 + 0.7 * w_)

# ---------------- c  Curve fitting and gene selection ----------------
header(2, "c", "Fit and gene selection")
cx = centre(2)
px0, px1, py0, py1 = cx - 37, cx + 38, 16, 84
axes(px0, py0, px1, py1, xl="u", yl="y")
f = lambda u: 0.1 + 0.75 * sig(u, 0.6, 0.1)
X = lambda u: px0 + 2 + u * (px1 - px0 - 8)
DOT, BASIS, FIT = "#555555", "#9a9a9a", "#000000"     # panel c: data, B-spline basis, fit and test
Y = lambda v: py1 - 2 - v * (py1 - py0 - 6)
ys = []
for _ in range(60):
    u = rng.random()
    y = min(1.0, max(0.0, f(u) + rng.gauss(0, 0.1)))
    wgt = 0.3 + 0.7 * rng.random()
    ys.append((y, wgt))
    circle(X(u), Y(y), 0.5 + 0.9 * wgt, fill=DOT, opacity=0.25)
# weighted cubic B-splines (thin) whose sum is the fitted curve (bold)
nb = 10
h = 1 / (nb - 3)
cs = [(k - 1) * h for k in range(nb)]
beta = [f(min(1, max(0, c))) for c in cs]
for c, b in zip(cs, beta):
    pts = [(X(u), Y(b * bspline((u - c) / h))) for u in (i / 120 for i in range(121)) if abs(u - c) < 2 * h]
    if len(pts) > 1:
        path(pts, stroke=BASIS, w=0.45, opacity=0.75)
mu = sum(y * w for y, w in ys) / sum(w for _, w in ys)
line(X(0), Y(mu), X(1), Y(mu), stroke=GREY, w=0.9, dash="2.2,1.6")
text(X(1) + 1, Y(mu) + 2, "*μ*", size=6.5, fill=GREY)
path([(X(i / 60), Y(sum(b * bspline((i / 60 - c) / h) for c, b in zip(cs, beta)))) for i in range(61)],
     stroke=FIT, w=1.6)
text(X(1) + 1, Y(f(1)) + 1, "*f*", size=6.5, fill=FIT)
# gene selection: observed F against its permutation null
hx0, hx1, hy0, hy1 = cx - 34, cx + 36, 96, 122
line(hx0, hy1, hx1, hy1, w=0.5, marker="ah")
for i in range(14):
    hb = math.exp(-((i - 3.0) ** 2) / 6.0) * (hy1 - hy0 - 6)
    rect(hx0 + 2 + i * 3.2, hy1 - hb, 2.8, hb, fill="#bdbdbd")
xf = hx1 - 9
line(xf, hy0 + 2, xf, hy1, stroke=FIT, w=1.3)
text(xf, hy0, "*F*", size=6.5, anchor="middle", fill=FIT)
text(hx0 + 13, hy1 + 7, "permutations", size=5.5, anchor="middle", fill=GREY)
text(xf, hy1 + 7, "q < 0.05", size=5.5, anchor="middle", fill=FIT)

# ---------------- d  Portrait and timing ----------------
header(3, "d", "Portrait and timing")
cx = centre(3)
curves = {"D": lambda u: sig(u, 0.32, 0.07), "P": lambda u: 0.1 + 0.8 * u, "E": lambda u: sig(u, 0.72, 0.05)}
o = (cx - 24, 50)
ex, ey, ed = (46, 0), (0, -32), (18, -13)
for (dx, dy), m in [(ex, "E"), (ey, "P"), (ed, "D")]:
    line(o[0], o[1], o[0] + dx, o[1] + dy, stroke="#000000", w=0.6, marker="ah")
    text(o[0] + dx + (2 if dx else -2), o[1] + dy + (2.5 if dy > -20 else 4), f"*z*^{{{m}}}", size=6,
         fill="#000000", anchor=("start" if dx else "end"))
pts = []
for i in range(61):
    u = i / 60
    a, b, c = curves["E"](u), curves["P"](u), curves["D"](u)
    pts.append((o[0] + 0.62 * (a * ex[0] + c * ed[0]), o[1] + 0.62 * (b * ey[1] + c * ed[1])))
circle(*pts[0], 1.3, fill=INK)
# the portrait curve as finished by hand for the paper (shortened end and smoothed last segment, so
# that the rounded arrowhead closes it); pts above follow the same curve and place its labels
PORTRAIT_D = "m 285.11,47.93 0.03,-0.28 0.04,-0.3 0.05,-0.29 0.06,-0.31 0.08,-0.32 0.09,-0.33 0.12,-0.35 0.15,-0.37 0.17,-0.4 0.22,-0.42 0.27,-0.46 0.31,-0.49 0.38,-0.53 0.43,-0.58 0.49,-0.62 0.55,-0.66 0.61,-0.7 0.63,-0.72 0.67,-0.74 0.66,-0.75 0.66,-0.73 0.62,-0.71 0.58,-0.68 0.53,-0.63 0.47,-0.6 0.43,-0.55 0.37,-0.51 0.34,-0.47 0.3,-0.43 0.29,-0.41 0.3,-0.38 0.31,-0.35 0.36,-0.34 0.43,-0.33 0.54,-0.31 0.68,-0.3 0.88,-0.3 1.11,-0.29 1.38,-0.28 1.68,-0.28 1.97,-0.28 2.21,-0.27 2.35,-0.27 2.37,-0.27 2.27,-0.27 2.06,-0.27 1.79,-0.27 c 0.89949,-0.131744 1.78437,-0.32906 2.67,-0.53"
add(f'<path d="{PORTRAIT_D}" fill="none" stroke="{INK}" stroke-width="1.2" stroke-linejoin="round" '
    'stroke-linecap="round" marker-end="url(#ahb)"/>')
text(pts[-1][0] - 2, pts[-1][1] - 4.5, "γ(u)", size=6, anchor="middle", weight="bold")
# one curve: u*, half-change point, width (10-90%), return
tx0, tx1, ty0, ty1 = cx - 36, cx + 34, 58, 90
sx = lambda u: tx0 + 1 + u * (tx1 - tx0 - 5)
sy = lambda v: ty1 - 1.5 - v * (ty1 - ty0 - 4)
g = lambda u: 0.05 + 0.85 * sig(u, 0.42, 0.07) - 0.4 * sig(u, 0.82, 0.05)
line(tx0, ty1, tx1, ty1, w=0.5, marker="ah")
text(tx1 + 1.5, ty1 + 2, "*u*", size=6)
grid = [i / 200 for i in range(201)]
g0 = g(0)
ustar = max(grid, key=lambda u: abs(g(u) - g0))
dstar = g(ustar) - g0
ux = lambda x: next(u for u in grid if (g(u) - g0) / dstar >= x)
line(sx(0), sy(g0), sx(1), sy(g0), stroke=GREY, w=0.4, dash="1.2,1")
path([(sx(u), sy(g(u))) for u in grid[::4]], stroke=INK, w=1.3)
line(sx(ustar), sy(g(ustar)), sx(ustar), ty1, stroke=GREY, w=0.5, dash="1.2,1")
text(sx(ustar), sy(g(ustar)) - 2.5, "*u*^{∗}", size=5.5, anchor="middle")
u12 = ux(0.5)
circle(sx(u12), sy(g(u12)), 1.3, fill=INK)
text(sx(u12) - 2, sy(g(u12)) - 1, "*u*_{1/2}", size=5.5, anchor="end")
u1, u9 = ux(0.1), ux(0.9)
yb = ty1 + 4.5
line(sx(u1), yb, sx(u9), yb, w=0.5)
line(sx(u1), yb - 1.5, sx(u1), yb + 1.5, w=0.5)
line(sx(u9), yb - 1.5, sx(u9), yb + 1.5, w=0.5)
text(sx(u9) + 2, yb + 2, "width", size=5.5)
line(sx(ustar), sy(g(ustar)), sx(1.0) + 3, sy(g(ustar)), stroke=GREY, w=0.4, dash="1.2,1")
line(sx(1.0) + 2, sy(g(ustar)), sx(1.0) + 2, sy(g(1)), w=0.6, marker="ah")
text(sx(1.0) + 3, sy(g(1)) + 8, "return", size=5.5, anchor="end")
# two curves: the lag between chromatin and expression
lx0, lx1, ly0, ly1 = cx - 36, cx + 34, 99.5, 123.5
lsx = lambda u: lx0 + 1 + u * (lx1 - lx0 - 5)
lsy = lambda v: ly1 - 1.5 - v * (ly1 - ly0 - 3)
line(lx0, ly1, lx1, ly1, w=0.5, marker="ah")
text(lx1 + 1.5, ly1 + 2, "*u*", size=6)
for m in ("D", "E"):
    path([(lsx(i / 60), lsy(curves[m](i / 60))) for i in range(61)], stroke=MC[m], w=1.3)
for u, m in [(0.32, "D"), (0.72, "E")]:
    line(lsx(u), lsy(0.5), lsx(u), ly1, stroke=MC[m], w=0.5, dash="1.2,1")
    circle(lsx(u), lsy(0.5), 1.3, fill=MC[m])
text(lsx(0.12), lsy(0.75), "D", size=6, fill=D, weight="bold")
text(lsx(0.86), lsy(0.45), "E", size=6, fill=E, weight="bold")
line(lsx(0.72), ly1 + 5, lsx(0.32), ly1 + 5, w=0.6, marker="ah")
text(lsx(0.52), ly1 + 12, "lag Δ^{D} < 0", size=5.5, anchor="middle")

# ---------------- e  Clustering and contribution of chromatin ----------------
header(4, "e", "Clustering")
cx = centre(4)
ms, n = 28, 18
mx, my = cx - ms / 2, 16
blocks = [0] * 7 + [1] * 5 + [2] * 6
for i in range(n):
    for j in range(n):
        v = 1 if i == j else (0.75 if blocks[i] == blocks[j] else 0.18) + rng.uniform(-0.12, 0.12)
        rect(mx + j * ms / n, my + i * ms / n, ms / n + 0.05, ms / n + 0.05, fill=INK, opacity=max(0.04, min(1, v)))
rect(mx, my, ms, ms, stroke=GREY, sw=0.4)
line(cx, my + ms + 1.5, cx, my + ms + 6.5, w=0.6, marker="ah")
shapes = [
    {"E": (0.75, 0.05, 1), "P": (0.5, 0.4, 1), "D": (0.35, 0.08, 1)},
    {"E": (0.5, 0.12, -1), "P": (0.5, 0.6, 0), "D": (0.6, 0.15, -1)},
    {"E": (0.5, 0.5, 0), "P": (0.5, 0.6, 0), "D": (0.45, 0.2, 1)},
]
bw, bh2, bg = 23, 20, 3.5
bx0, byy = cx - (3 * bw + 2 * bg) / 2, 52
for k, sh in enumerate(shapes):
    gx = bx0 + k * (bw + bg)
    rect(gx, byy, bw, bh2, fill="#f6f6f6")
    for m, (c, s, d) in sh.items():
        def curve(u, c=c, s=s, d=d, jc=0.0, js=1.0):
            v = 0.5 if d == 0 else (sig(u, c + jc, s * js) if d > 0 else 1 - sig(u, c + jc, s * js))
            return 0.12 + 0.76 * v
        for _ in range(5):
            jc, js, off = rng.uniform(-0.08, 0.08), rng.uniform(0.7, 1.4), rng.uniform(-0.08, 0.08)
            path([(gx + 1.5 + i / 30 * (bw - 3), byy + bh2 - 1.5 - (curve(i / 30, jc=jc, js=js) + off) * (bh2 - 3))
                  for i in range(31)], stroke=MC[m], w=0.35, opacity=0.45)
        path([(gx + 1.5 + i / 30 * (bw - 3), byy + bh2 - 1.5 - curve(i / 30) * (bh2 - 3)) for i in range(31)],
             stroke=MC[m], w=1.1)
    text(gx + bw / 2, byy + bh2 + 6.5, f"c{k + 1}", size=5.5, anchor="middle", fill=GREY)
# contribution of chromatin: the same genes partitioned from E alone and from E+P+D
# (dot colour = E cluster; outlines = clusters of each representation)
CA, CB = "#a75e97", "#3a8f9e"


def group(cx_, cy_, rx_, ry_, cols):
    add(f'<ellipse cx="{cx_:.2f}" cy="{cy_:.2f}" rx="{rx_:.2f}" ry="{ry_:.2f}" fill="#f6f6f6" '
        f'stroke="{GREY}" stroke-width="0.5"/>')
    per_row = max(1, math.ceil(len(cols) / 2)) if len(cols) > 4 else len(cols)
    rows = math.ceil(len(cols) / per_row)
    for i, col in enumerate(cols):
        r_, c_ = divmod(i, per_row)
        n_row = min(per_row, len(cols) - r_ * per_row)
        circle(cx_ + (c_ - (n_row - 1) / 2) * 4.4, cy_ + (r_ - (rows - 1) / 2) * 4.4, 1.6, fill=col)


lx, rx = cx - 23, cx + 21
text(lx, 89.5, "E", size=6.5, fill="#000000", anchor="middle")
text(rx, 89.5, "E+P+D", size=6.5, anchor="middle")
group(lx, 102.5, 15, 8.5, [CA] * 8)
group(lx, 124.5, 15, 8.5, [CB] * 6)
group(rx, 99.5, 17, 6, [CA] * 5 + [CB])
group(rx, 114.5, 17, 6, [CA] * 3 + [CB])
group(rx, 129.5, 17, 6, [CB] * 4)
line(lx + 15.5, 113.5, rx - 20.5, 113.5, w=0.6, marker="ah")

add("</svg>")
open(sys.argv[1], "w").write("\n".join(out))
print("written", sys.argv[1])
