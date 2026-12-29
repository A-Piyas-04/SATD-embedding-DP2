from pathlib import Path

from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate

out = Path(__file__).with_name("Thesis_Future_Plan.pdf")

doc = SimpleDocTemplate(
    str(out),
    pagesize=A4,
    leftMargin=22 * mm,
    rightMargin=22 * mm,
    topMargin=20 * mm,
    bottomMargin=20 * mm,
    title="Future Plan after DP2: Thesis and Publication",
    author="SATD Project Team",
)

styles = getSampleStyleSheet()

title = ParagraphStyle(
    "DocTitle",
    parent=styles["Heading1"],
    fontName="Times-Bold",
    fontSize=14,
    leading=18,
    alignment=TA_CENTER,
    spaceAfter=6,
)

subtitle = ParagraphStyle(
    "SubTitle",
    parent=styles["Normal"],
    fontName="Times-Roman",
    fontSize=10.5,
    leading=14,
    alignment=TA_CENTER,
    spaceAfter=16,
)

heading = ParagraphStyle(
    "SecHead",
    parent=styles["Heading2"],
    fontName="Times-Bold",
    fontSize=11.5,
    leading=15,
    spaceBefore=12,
    spaceAfter=6,
)

body = ParagraphStyle(
    "Body",
    parent=styles["Normal"],
    fontName="Times-Roman",
    fontSize=11,
    leading=15,
    alignment=TA_JUSTIFY,
    spaceAfter=8,
)

rq = ParagraphStyle(
    "RQ",
    parent=styles["Normal"],
    fontName="Times-Roman",
    fontSize=11,
    leading=15,
    leftIndent=14,
    spaceAfter=4,
)

closing = ParagraphStyle(
    "Closing",
    parent=styles["Normal"],
    fontName="Times-Roman",
    fontSize=11,
    leading=15,
    spaceBefore=10,
    spaceAfter=4,
)

story = [
    Paragraph("Future Plan after DP2: Thesis and Publication", title),
    Paragraph("Prepared for discussion with the project supervisor", subtitle),
    Paragraph("1. Purpose", heading),
    Paragraph(
        "This note outlines our plan for the thesis stage after completing Design Project 2. "
        "We intend to continue from the SATD embedding work rather than begin an unrelated topic.",
        body,
    ),
    Paragraph("2. What we completed in DP2", heading),
    Paragraph(
        "In DP2 we studied Self-Admitted Technical Debt (SATD) across code comments, issues, "
        "commit messages, and pull requests. We compared frozen text embeddings with lightweight "
        "classifiers against the Sutoyo baseline for two tasks: identification (whether text contains "
        "SATD) and categorization (what type of debt it is).",
        body,
    ),
    Paragraph(
        "The main finding was that categorization worked well with the cheaper setup, while "
        "identification depended strongly on how the training data was prepared, not only on which "
        "embedding model we used. We also applied the issue models to a large collection of real "
        "GitHub issues.",
        body,
    ),
    Paragraph("3. Near-term publication plan", heading),
    Paragraph(
        "We will prepare a paper for the end-of-January publication window, specifically the "
        "TechDebt tool track (deadline around 31 January). This fits our current schedule better "
        "than an earlier December deadline.",
        body,
    ),
    Paragraph("4. Thesis direction", heading),
    Paragraph(
        "For the thesis, we will keep the same modeling approach and look more carefully at how "
        "AI coding tools affect self-admitted technical debt. In simple terms, we want to study "
        "debt admissions linked to tools such as Copilot or ChatGPT, and whether those cases "
        "differ from ordinary SATD in type, wording, or time to resolve.",
        body,
    ),
    Paragraph("5. Proposed research questions", heading),
    Paragraph(
        "RQ1. Can our current SATD detectors reliably flag AI-tool-related debt admissions in real project text?",
        rq,
    ),
    Paragraph(
        "RQ2. How do AI-linked SATD instances differ from classic SATD in type and wording?",
        rq,
    ),
    Paragraph(
        "RQ3. Do AI-linked SATD items take longer or shorter to resolve than similar non-AI SATD?",
        rq,
    ),
    Paragraph(
        "RQ4. Does the data-preparation protocol still matter as much when we evaluate on newer, AI-influenced project text?",
        rq,
    ),
    Paragraph(
        "We would appreciate your feedback so that we can fix the final scope before writing the paper and starting the thesis work.",
        closing,
    ),
    Paragraph("Thank you.", closing),
]

doc.build(story)
print(out)
