# Head of Data and AI

Interview questions and answers for the path from senior Data and AI engineer to Head of Data and AI, written as a LaTeX book.

The latest build is [Head-of-Data-and-AI.pdf](Head-of-Data-and-AI.pdf).

## Layout

```
main.tex            book structure: front matter, seven parts, 32 chapters
preamble.tex        packages, fonts, page style, code and table styling
frontmatter/        title page and preface
chapters/           one .tex file per chapter (NN-slug.tex)
Makefile            build shortcuts
.latexmkrc          latexmk configuration (XeLaTeX, output in build/)
```

## Building

The book needs XeLaTeX (or LuaLaTeX) because it uses Unicode fonts. Any of these works:

- TeX Live or MacTeX: `make` (runs `latexmk`), output `build/main.pdf`
- Tectonic (`brew install tectonic`): `make tectonic`
- Overleaf: upload the repository and set the compiler to XeLaTeX

`make book` builds with Tectonic and copies the result to `Head-of-Data-and-AI.pdf`.

To compile only the chapter you are editing, uncomment `\includeonly{...}` in `main.tex`.

## Conventions

- Each question is a `\section` and is labelled `q:N.M`, for example `\label{q:8.11}`. Refer to one with `Question~\ref{q:8.11}` or `\hyperref[q:8.11]{text}`.
- Each chapter is labelled `ch:NN`, for example `\ref{ch:08}`.
- `\chaptertoc` after `\chapter{...}` prints the list of questions in that chapter.
- Headings below a question (`\subsection*`, `\subsubsection*`) are unnumbered.
- Python code blocks use the `Shaded`/`Highlighting` environments; plain code and diagrams use `verbatim`. Both wrap long lines.
