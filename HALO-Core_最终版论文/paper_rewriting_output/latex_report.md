# LaTeX and Final-Format Report

## Outcome

- Canonical manuscript: `final_paper/paper.zh.md`
- LaTeX source: `final_paper/main.tex`
- Bibliography: `final_paper/references.bib`
- LaTeX structural guard: **PASS**，0 errors，0 warnings
- Top-level section economy: **PASS**，6 sections，budget 6
- TeX engine available in this workspace: **No**
- Claimed as compiled by TeX: **No**

## Build Path

`main.tex` is a complete ctexart source generated from the same canonical Chinese manuscript as the Word and PDF artifacts. Because the current Windows workspace has no TeX engine, the submission PDF was generated directly with ReportLab from that canonical manuscript rather than falsely reported as a TeX compilation. The TeX source nevertheless passed citation-key, brace, environment and structure checks against `references.bib`.

The user-facing PDF and Word document share the same title, abstract, six body sections, tables, figures and 26-item reference list. `main.pdf` and `paper.pdf` are byte-identical.

## PDF Verification

| Check | Result |
|---|---|
| Page format | A4，595.276×841.89 pt |
| Page count | 19 |
| PDF version | 1.4 |
| PDF SHA-256 | `ad181b8de55c54b8ae9343091cffcb5da52f75482906fe8e4e1aeaa8811cd0f2` |
| Render test | PASS，19 pages rendered by Poppler |
| Visual inspection | PASS，cover、abstract、TOC、tables、four figures、references inspected |
| Figure 3 unit | PASS，y-axis directly uses ms rather than scaled unit |
| Blank-page issue | None；page 19 is a natural partially filled final reference page |

## Word Verification

| Check | Result |
|---|---|
| File | `final_paper/paper.zh.docx` |
| Word guard | PASS |
| Extracted text length | 22,428 |
| Paragraph count | 382 |
| Font policy | SimSun/宋体 for Chinese，Times New Roman for Latin text |
| Title identity | PASS |
| Live TOC field | Present，configured to update on open |

## Rebuild Command

```powershell
& 'C:\Users\Jazzyl\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' `
  'HALO-Core_最终版论文\paper_rewriting_output\scripts\build_final_paper.py'
```

After rebuilding, run `word_guard.py --fix-fonts`, `latex_guard.py` and the PDF render check again because generated binaries receive new hashes.
