# Contributing

Thanks for helping improve the book. Corrections, clearer answers and new questions are all welcome.

## Before you start

- For a small fix (typo, wrong number, broken reference), open a pull request directly.
- For a new question or a rewrite of an answer, open an issue first with the
  "Suggest a question" or "Report an error" template, so we can agree on it before you write it.

## Workflow

1. Fork the repository and create a branch from `main`.
2. Make your change in `chapters/NN-*.tex`. See [Writing conventions](README.md#writing-conventions) for the markup.
3. Build and check the whole book:

   ```sh
   make
   make check
   ```

4. Open a pull request. CI builds the book and runs the same check; the PDF is attached to the run as an artifact.

Do not commit `main.pdf` in your pull request. The maintainer rebuilds and commits it after merging, which avoids merge conflicts on the binary file.

## Adding or removing a question

Question labels must equal the printed number: `\label{q:17.40}` is question 17.40.
Numbering is automatic, so inserting or deleting a question shifts every later question in that chapter.
When you do this:

1. Prefer adding new questions at the end of a chapter.
2. If you must insert or delete in the middle, renumber the labels of every later question in the chapter, and update every `\qref{...}` and `\alsoasked{...}` that points to them, in all chapters.
3. Run `make` and `make check`; it lists any label that no longer matches its number and any reference that no longer resolves.

## Style

- Lead with the answer, then the reasoning, then pitfalls or trade-offs.
- End each question with an `interviewanswer` box: the one or two sentences to say out loud.
- Keep code short and runnable; write it as-is inside `minted`, with no escaping.
- Add an `\index{...}` entry for the main term the question answers.

## Licence

By contributing, you agree that your contribution is licensed under the same
[CC BY-NC-SA 4.0](LICENSE) licence as the rest of the book.
