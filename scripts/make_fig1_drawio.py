"""Fig. 1 of the manuscript as a draw.io diagram. Writes Fig1.drawio; export with draw.io desktop:
    drawio -x -f pdf --crop -o Fig1.pdf Fig1.drawio
Formulas are LaTeX labels (math enabled in the diagram).
Panels: (a) scoring of a test window, (b) label-free calibration, (c) optional dispersion-gated update,
(d) two synthetic residual maps with equal mean and different dispersion."""
import numpy as np
from xml.sax.saxutils import escape

FONT = "fontFamily=Helvetica;fontSize=13;"
cells, eid = [], [0]


def nid():
    eid[0] += 1; return f"c{eid[0]}"


def q(s): return escape(s, {'"': "&quot;"})


def box(x, y, w, h, label, fill="#f5f5f5", stroke="#666666", extra="", rounded=1):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="{q(label)}" style="rounded={rounded};arcSize=8;whiteSpace=wrap;html=1;{FONT}fillColor={fill};strokeColor={stroke};{extra}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def text(x, y, w, h, label, extra="align=left;verticalAlign=middle;"):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="{q(label)}" style="text;html=1;whiteSpace=wrap;{FONT}{extra}" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return i


def edge(s, t, extra="", pts=None):
    i = nid()
    g = '<mxGeometry relative="1" as="geometry">' + (('<Array as="points">' + "".join(f'<mxPoint x="{a}" y="{b}"/>' for a, b in pts) + '</Array>') if pts else "") + '</mxGeometry>'
    cells.append(f'<mxCell id="{i}" style="edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=5;strokeColor=#333333;strokeWidth=1;{extra}" edge="1" parent="1" source="{s}" target="{t}">{g}</mxCell>')
    return i


def panel(x, y, w, h, title):
    i = nid()
    cells.append(f'<mxCell id="{i}" value="" style="rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#b3b3b3;dashed=1;dashPattern=4 3;" vertex="1" parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    text(x + 6, y + 3, w - 12, 20, f"<b>{title}</b>", "align=left;verticalAlign=top;")
    return i


BLUE, BLUE_S = "#dae8fc", "#6c8ebf"; GREEN, GREEN_S = "#d5e8d4", "#82b366"; ORANGE, ORANGE_S = "#ffe6cc", "#d79b00"
GRAY, GRAY_S = "#f5f5f5", "#666666"

# ---------------- (a) scoring of a test window ----------------
W = 680
panel(0, 0, W, 196, "(a) Scoring a test window (one forward pass)")
yA = 46
b1 = box(10, yA + 34, 88, 74, r"<b>Test window</b><br>\(\mathbf{X}_i \in \mathbb{R}^{L\times C}\)")
b2 = box(116, yA + 22, 112, 98, r"<b>Reconstruction</b><br>RevIN, encoder–decoder \(g_{\theta}\), inverse RevIN<br>\(\to \hat{\mathbf{X}}_i\)")
b3 = box(246, yA + 30, 112, 82, r"<b>Squared residual</b><br>per entry \((t,c)\)<br>\(e_{i,t,c} = (x-\hat{x})^2\)")
ya, ys, yd = yA, yA + 50, yA + 100
s_a = box(380, ya, 126, 42, r"<b>Last-step error</b><br>\(a_{i,L} = \tfrac{1}{C}\sum_c e_{i,L,c}\)")
s_s = box(380, ys, 126, 42, r"<b>Window mean</b><br>\(s_i = \tfrac{1}{N}\sum_{t,c} e_{i,t,c}\)")
s_d = box(380, yd, 126, 42, r"<b>Dispersion</b><br>\(d_i = \mathrm{SD}_{t,c}(e_{i,t,c})\)", BLUE, BLUE_S, "strokeWidth=1.5;")
fu = box(530, yA + 6, 140, 70, r"<b>Fused score</b><br>\(f_i = \dfrac{a_{i,L}}{\tau_0} + \lambda\,\dfrac{d_i}{d_{\mathrm{thr}}}\)", BLUE, BLUE_S, "strokeWidth=1.5;")
al = box(530, yA + 98, 140, 44, r"<b>Alarm</b> at \(T\) if \(f_i > \tau_f\)", "#f8cecc", "#b85450")
edge(b1, b2); edge(b2, b3)
for t_ in (s_a, s_s, s_d): edge(b3, t_, "exitX=1;exitY=0.5;entryX=0;entryY=0.5;")
edge(s_a, fu, "exitX=1;exitY=0.5;entryX=0;entryY=0.3;")
edge(s_d, fu, "exitX=1;exitY=0.5;entryX=0;entryY=0.8;", pts=[(518, yd + 21), (518, yA + 62)])
edge(fu, al, "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")

# ---------------- (b) label-free calibration ----------------
yB = 212
panel(0, yB, 334, 176, "(b) Label-free calibration (training data only)")
text(10, yB + 26, 314, 20, "Training stream", "align=left;verticalAlign=middle;fontColor=#333333;")
fit = box(10, yB + 48, 196, 30, r"\(\mathcal{D}_{\mathrm{fit}}\): trains \(g_{\theta}\)", GRAY, GRAY_S, "align=left;spacingLeft=6;", rounded=0)
cal = box(156, yB + 48, 50, 30, r"\(\mathcal{D}_{\mathrm{cal}}\)", GREEN, GREEN_S, "fontStyle=0;", rounded=0)
val = box(206, yB + 48, 118, 30, r"\(\mathcal{D}_{\mathrm{val}}\): held out", GREEN, GREEN_S, rounded=0)
c1 = box(176, yB + 104, 148, 62, r"\(\tau_0 = Q_{0.99}(s)\)<br>\(d_{\mathrm{thr}} = Q_{0.95}(d)\)<br>on \(\mathcal{D}_{\mathrm{val}}\)", GREEN, GREEN_S)
c2 = box(10, yB + 104, 150, 62, r"\(\tau_f = Q_{0.99}(f)\)<br>on \(\mathcal{D}_{\mathrm{cal}}\)", GREEN, GREEN_S)
edge(val, c1, "exitX=0.5;exitY=1;entryX=0.6;entryY=0;")
edge(cal, c2, "exitX=0.5;exitY=1;entryX=0.7;entryY=0;")
edge(c1, c2, "exitX=0;exitY=0.5;entryX=1;entryY=0.5;dashed=1;", None)

# ---------------- (c) optional dispersion-gated update ----------------
panel(346, yB, 334, 176, "(c) Optional dispersion-gated update")
g1 = box(356, yB + 30, 314, 46, r"<b>Gate</b> \(q_i = \mathbb{1}[s_i \le \tau_k]\,\mathbb{1}[d_i \le d_{\mathrm{thr}}]\)", ORANGE, ORANGE_S)
g2 = box(356, yB + 96, 150, 70, r"One Adam step on the last decoder layer, admitted windows only", ORANGE, ORANGE_S)
g3 = box(520, yB + 96, 150, 70, r"\(\tau_k\): running \(Q_{0.99}\) of earlier \(s_i\) with \(d_i \le d_{\mathrm{thr}}\)", GRAY, GRAY_S)
edge(g1, g2, "exitX=0.25;exitY=1;entryX=0.5;entryY=0;")
edge(g3, g1, "exitX=0.5;exitY=0;entryX=0.75;entryY=1;dashed=1;")

# ---------------- (d) residual maps ----------------
yD = 404
panel(0, yD, W, 128, r"(d) Same window mean \(s_i\), different dispersion \(d_i\) (synthetic residual maps)")
rng = np.random.default_rng(3)
nt, nc, cs = 24, 9, 7.0
diffuse = rng.exponential(1.0, size=(nc, nt)); diffuse /= diffuse.mean()
conc = rng.exponential(0.25, size=(nc, nt)); idx = rng.choice(nt * nc, 8, replace=False)
conc.flat[idx] += rng.uniform(6, 12, 8); conc /= conc.mean()
for k, (mp, lab) in enumerate(((diffuse, r"Error spread over the window: low \(d_i\)"), (conc, r"Error in a few cells: high \(d_i\)"))):
    x0, y0 = 24 + k * 340, yD + 34
    for r in range(nc):
        for c in range(nt):
            v = min(mp[r, c] / 5.0, 1.0); g = int(round(255 * (1 - v)))
            col = f"#{g:02x}{g:02x}{g:02x}"
            i = nid()
            cells.append(f'<mxCell id="{i}" value="" style="rounded=0;html=1;fillColor={col};strokeColor=#d9d9d9;strokeWidth=0.5;" vertex="1" parent="1"><mxGeometry x="{x0 + c * cs:.1f}" y="{y0 + r * cs:.1f}" width="{cs}" height="{cs}" as="geometry"/></mxCell>')
    text(x0 + nt * cs + 8, y0 - 4, 300 - nt * cs - 8 + 140 - 140, 72, lab, "align=left;verticalAlign=middle;")
text(24, yD + 34 + nc * cs + 6, 640, 20, r"Time steps \(t\) across, channels \(c\) down; darker = larger \(e_{i,t,c}\); both maps have the same mean.", "align=left;verticalAlign=top;fontColor=#4d4d4d;")

xml = ('<mxfile host="drawio"><diagram name="Fig1"><mxGraphModel dx="800" dy="600" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" '
       'fold="1" page="0" pageScale="1" math="1" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) + "</root></mxGraphModel></diagram></mxfile>")
open("Fig1.drawio", "w", encoding="utf-8").write(xml)
print("cells:", len(cells))
