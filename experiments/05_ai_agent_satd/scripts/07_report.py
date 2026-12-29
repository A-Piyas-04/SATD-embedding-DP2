"""Builds reports/AI_SATD_Supervisor_Update.pdf from the result files."""
import json, os
import matplotlib
from PIL import Image as PI
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, Image, KeepTogether, ListFlowable, ListItem, PageTemplate, Paragraph, Spacer, Table, TableStyle)
F = os.path.join(matplotlib.get_data_path(), "fonts/ttf/")
for n, f in (("B", "DejaVuSans"), ("BB", "DejaVuSans-Bold"), ("BI", "DejaVuSans-Oblique")): pdfmetrics.registerFont(TTFont(n, F + f + ".ttf"))
pdfmetrics.registerFontFamily("B", normal="B", bold="BB", italic="BI", boldItalic="BB")
W = "data/processed"
M, V, D = [json.load(open(f"{W}/{f}.json")) for f in ("measures", "validation", "dataset_summary")]
ML = json.load(open("results/ml_results.json"))
INK, MUT, LINE, TINT, ACC = [colors.HexColor(c) for c in ("#191919", "#5c5c5c", "#d9d9d9", "#f3f6fa", "#1b5fb0")]
P = lambda n, **k: ParagraphStyle(n, **{**dict(fontName="B", fontSize=9.2, leading=13.4, textColor=INK, spaceAfter=5), **k})
body, small, h1, h2 = P("b"), P("s", fontSize=7.8, leading=10.6, textColor=MUT), P("h1", fontName="BB", fontSize=13, leading=17, spaceBefore=12, spaceAfter=5, textColor=ACC, keepWithNext=1), P("h2", fontName="BB", fontSize=10, leading=14, spaceBefore=6, spaceAfter=3, keepWithNext=1)
cell, cellb = P("c", fontSize=7.9, leading=10.5, spaceAfter=0), P("cb", fontName="BB", fontSize=7.9, leading=10.5, spaceAfter=0)
S = []
p = lambda t, s=body: S.append(Paragraph(t, s))
def bullets(items, num=False): S.append(ListFlowable([ListItem(Paragraph(i, P("li", spaceAfter=3)), leftIndent=14) for i in items], bulletType="1" if num else "bullet", bulletFontName="B", bulletFontSize=9 if num else 7, leftIndent=14, bulletOffsetY=0 if num else -1)); S.append(Spacer(1, 4))
def table(rows, widths, note=None):
    t = Table([[Paragraph(str(c), cellb if i == 0 else cell) for c in r] for i, r in enumerate(rows)], colWidths=[w * mm for w in widths], repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("BACKGROUND", (0, 0), (-1, 0), TINT), ("LINEBELOW", (0, 0), (-1, -1), .4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5), ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]))
    S.append(t); S.append(Spacer(1, 3)); p(note, small) if note else S.append(Spacer(1, 4))
def fig(name, cap, w=168):
    a, b = PI.open(f"results/figures/{name}.png").size
    S.append(KeepTogether([Image(f"results/figures/{name}.png", w * mm, w * mm * b / a), Paragraph(cap, small), Spacer(1, 5)]))
n = lambda x: f"{x:,}"
or_ = lambda d, k="or": f"{d[k]:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]"
exec(open("scripts/report_ml_points.py", encoding="utf-8").read())
exec(open("scripts/report_text.py", encoding="utf-8").read())
def foot(c, d):
    c.setFont("B", 7.5); c.setFillColor(MUT); c.drawString(21 * mm, 11 * mm, "AI coding agents and SATD: progress update, 28 December 2026"); c.drawRightString(189 * mm, 11 * mm, f"Page {d.page}")
os.makedirs("reports", exist_ok=True)
doc = BaseDocTemplate("reports/AI_SATD_Supervisor_Update.pdf", pagesize=A4, title="AI Coding Agents and Self-Admitted Technical Debt: Progress Update", author="SATD thesis group")
doc.addPageTemplates(PageTemplate(frames=[Frame(21 * mm, 17 * mm, 168 * mm, 263 * mm, 0, 0, 0, 0)], onPage=foot)); doc.build(S)
print("pages", doc.page)
