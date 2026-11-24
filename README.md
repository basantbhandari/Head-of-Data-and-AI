# Head of Data and AI

Interview questions and answers for the path from senior Data and AI engineer to Head of Data and AI, written as a LaTeX book.

## Layout

```
main.tex            book structure: front matter, seven parts, 33 chapters, index
preamble.tex        packages, fonts, page style, code and table styling
frontmatter/        title page and preface
chapters/           one .tex file per chapter (NN-slug.tex)
Makefile            build shortcuts
.latexmkrc          latexmk configuration (XeLaTeX, output in build/)
```

## Building

The book is built with MacTeX using `latexmk` and XeLaTeX. Install MacTeX with `brew install --cask mactex`, then open a new terminal so `/Library/TeX/texbin` is on your `PATH`.

| Command | What it does |
| --- | --- |
| `make` | Build `build/main.pdf` |
| `make watch` | Rebuild on every save and keep the PDF open |
| `make chapter CH=05` | Build only chapter 5 into `build/chapter-05.pdf` (fast while writing) |
| `make book` | Full build, then copy it to `Head-of-Data-and-AI.pdf` for committing |
| `make clean` | Remove `build/` |

`latexmk` alone does the same as `make`; its settings are in `.latexmkrc`. Every chapter starts with `% !TEX root = ../main.tex`, so TeXShop (installed with MacTeX) compiles the whole book when you typeset from a chapter file.

Run a full `make` before `make chapter` so cross-references to other chapters resolve.

## Writing conventions

A question looks like this:

```latex
\section{What is the KV cache?}\label{q:17.40}
\index{KV cache}

Body text. Cross-reference another question with see \qref{13.21},
or a chapter with Chapter~\ref{ch:27}.

\begin{minted}{python}
cache = {}   # plain code, highlighted at build time
\end{minted}

\begin{interviewanswer}
The one- or two-sentence answer to give in the interview.
\end{interviewanswer}

\alsoasked{13.21}
```

| Markup | Use |
| --- | --- |
| `\section{...}\label{q:N.M}` | A question. Numbering is automatic; keep the label equal to the printed number. |
| `\qref{N.M}` | Clickable reference to a question; prints `N.M`. `\qtitle{N.M}` prints its title. |
| `Chapter~\ref{ch:NN}` | Reference to a chapter. |
| `\begin{minted}{python}` | Code block (also `sql`, `yaml`, `bash`, `json`, `text`). Write code as-is, no escaping. |
| `\begin{interviewanswer}` | The short answer to say out loud, shown in an "In the interview" box. |
| `\alsoasked{N.M}` | Points to a question that covers the same ground from another angle. |
| `\index{term}` | Adds the question to the index. Use `\index{sortkey@Shown term}` to control sorting. |
| `Y{0.25}` | Table column taking 25% of the line, e.g. `\begin{longtable}[]{@{}Y{0.3}Y{0.7}@{}}`. |
| `\subsection*{...}` | Unnumbered heading inside an answer. |

Each chapter starts with `\chaptertoc`, which lists its questions. The index style lives in `index.ist`.
