# MARGO in LNCS

Upload the archive into a new Overleaf project. Select main.tex and pdfLaTeX. The text, equations, tables, two diagrams and references are editable. references.bbl is a supplied bibliography included directly by the manuscript. No BibTeX run is needed. The text is a condensed edition of the longer draft.

Run each command three times from this directory to resolve references.

    pdflatex -halt-on-error main.tex
    pdflatex -halt-on-error -jobname=print '\def\printversion{1}\input{main.tex}'

To build monochrome on Overleaf, add the following line before the printversion test in main.tex.

    \def\printversion{1}

The plots are supplied as vector PDFs. The energy scripts optionally regenerate the energy bars with NumPy and Matplotlib. The adaptation curves were redrawn from paths in the full manuscript, as documented in its separate rebuild archive. This is a draft. Replace the draft line with verified affiliations and provide a corresponding author when the venue requires it. Confirm the Fine-tuning DRL protocol before submission.

Springer's class and bibliography style are unchanged. See README.md for license and credit.
