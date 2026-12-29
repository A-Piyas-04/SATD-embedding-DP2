const { Document, Packer, Paragraph, TextRun, AlignmentType } = require("docx");
const fs = require("fs");
const path = require("path");

const out = path.join(__dirname, "Thesis_Future_Plan.docx");

const doc = new Document({
  styles: {
    default: {
      document: {
        run: { font: "Times New Roman", size: 22 },
        paragraph: { spacing: { after: 160, line: 276 } },
      },
      title: {
        run: { font: "Times New Roman", size: 28, bold: true },
        paragraph: {
          alignment: AlignmentType.CENTER,
          spacing: { after: 80, line: 276 },
        },
      },
      heading1: {
        run: { font: "Times New Roman", size: 23, bold: true },
        paragraph: { spacing: { before: 240, after: 120, line: 276 }, keepNext: true },
      },
    },
  },
  sections: [
    {
      properties: {
        page: {
          margin: { top: 1134, bottom: 1134, left: 1247, right: 1247 },
        },
      },
      children: [
        new Paragraph({
          style: "Title",
          children: [
            new TextRun({
              text: "Future Plan after DP2: Thesis and Publication",
              bold: true,
              font: "Times New Roman",
              size: 28,
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.CENTER,
          spacing: { after: 320 },
          children: [
            new TextRun({
              text: "Prepared for discussion with the project supervisor",
              font: "Times New Roman",
              size: 21,
            }),
          ],
        }),

        new Paragraph({
          style: "Heading1",
          children: [new TextRun({ text: "1. Purpose", bold: true, font: "Times New Roman", size: 23 })],
        }),
        new Paragraph({
          alignment: AlignmentType.BOTH,
          children: [
            new TextRun({
              text:
                "This note outlines our plan for the thesis stage after completing Design Project 2. We intend to continue from the SATD embedding work rather than begin an unrelated topic.",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),

        new Paragraph({
          style: "Heading1",
          children: [
            new TextRun({
              text: "2. What we completed in DP2",
              bold: true,
              font: "Times New Roman",
              size: 23,
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.BOTH,
          children: [
            new TextRun({
              text:
                "In DP2 we studied Self-Admitted Technical Debt (SATD) across code comments, issues, commit messages, and pull requests. We compared frozen text embeddings with lightweight classifiers against the Sutoyo baseline for two tasks: identification (whether text contains SATD) and categorization (what type of debt it is).",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.BOTH,
          children: [
            new TextRun({
              text:
                "The main finding was that categorization worked well with the cheaper setup, while identification depended strongly on how the training data was prepared, not only on which embedding model we used. We also applied the issue models to a large collection of real GitHub issues.",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),

        new Paragraph({
          style: "Heading1",
          children: [
            new TextRun({
              text: "3. Near-term publication plan",
              bold: true,
              font: "Times New Roman",
              size: 23,
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.BOTH,
          children: [
            new TextRun({
              text:
                "We will prepare a paper for the end-of-January publication window, specifically the TechDebt tool track (deadline around 31 January). This fits our current schedule better than an earlier December deadline.",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),

        new Paragraph({
          style: "Heading1",
          children: [
            new TextRun({
              text: "4. Thesis direction",
              bold: true,
              font: "Times New Roman",
              size: 23,
            }),
          ],
        }),
        new Paragraph({
          alignment: AlignmentType.BOTH,
          children: [
            new TextRun({
              text:
                "For the thesis, we will keep the same modeling approach and look more carefully at how AI coding tools affect self-admitted technical debt. In simple terms, we want to study debt admissions linked to tools such as Copilot or ChatGPT, and whether those cases differ from ordinary SATD in type, wording, or time to resolve.",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),

        new Paragraph({
          style: "Heading1",
          children: [
            new TextRun({
              text: "5. Proposed research questions",
              bold: true,
              font: "Times New Roman",
              size: 23,
            }),
          ],
        }),
        new Paragraph({
          indent: { left: 200 },
          children: [
            new TextRun({
              text:
                "RQ1. Can our current SATD detectors reliably flag AI-tool-related debt admissions in real project text?",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),
        new Paragraph({
          indent: { left: 200 },
          children: [
            new TextRun({
              text: "RQ2. How do AI-linked SATD instances differ from classic SATD in type and wording?",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),
        new Paragraph({
          indent: { left: 200 },
          children: [
            new TextRun({
              text:
                "RQ3. Do AI-linked SATD items take longer or shorter to resolve than similar non-AI SATD?",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),
        new Paragraph({
          indent: { left: 200 },
          children: [
            new TextRun({
              text:
                "RQ4. Does the data-preparation protocol still matter as much when we evaluate on newer, AI-influenced project text?",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),

        new Paragraph({
          spacing: { before: 200 },
          alignment: AlignmentType.BOTH,
          children: [
            new TextRun({
              text:
                "We would appreciate your feedback so that we can fix the final scope before writing the paper and starting the thesis work.",
              font: "Times New Roman",
              size: 22,
            }),
          ],
        }),
        new Paragraph({
          children: [
            new TextRun({ text: "Thank you.", font: "Times New Roman", size: 22 }),
          ],
        }),
      ],
    },
  ],
});

Packer.toBuffer(doc).then((buffer) => {
  fs.writeFileSync(out, buffer);
  console.log(out);
});
