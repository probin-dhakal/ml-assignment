# IEEE Conference Paper Manuscript Guide

This folder contains the complete IEEE conference paper drafted strictly from the project's actual experimental artifacts and vector `.pdf` figures:

1. **`main.tex` + `references.bib`** — Official two-column `\documentclass[conference]{IEEEtran}` LaTeX source and BibTeX database referencing the vector `.pdf` plots in `../results/` (or `./figures/` on Overleaf).
2. **`IEEE_Conference_Paper.md`** — Full IEEE-structured Markdown manuscript with rendered equations, tables, and embedded 300-DPI PNG figures.
3. **`IEEE_Conference_Paper.docx`** — Editable Microsoft Word document generated via `pandoc` with embedded figures, equations, and tables.
4. **`bundle_overleaf.sh`** — Packages `main.tex`, `references.bib`, and the 7 vector `.pdf` figures into `overleaf_ieee_paper.zip` without duplicating files in the repository.

## Compiling on Overleaf (Recommended for IEEE PDF Submission)

1. Run the bundler script from the project root:
   ```bash
   bash paper/bundle_overleaf.sh
   ```
2. On Overleaf, click **New Project -> Upload Project** and select `paper/overleaf_ieee_paper.zip`.
3. Update the author block (`\author{...}`) in `main.tex` with your name, department, university, and email, then click **Recompile**.

## Compiling Locally with TeX Live / MacTeX

```bash
cd paper
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```
