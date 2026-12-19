# Disimpy JOSS paper

This directory contains the source files and the published PDF of the
[JOSS paper](https://doi.org/10.21105/joss.02527) that introduced Disimpy.

`paper.md`, `paper.bib`, and the two figures are the files from the
[`v0.1.1` tag](https://github.com/kerkelae/disimpy/tree/v0.1.1), which is the
version that JOSS reviewed. `paper.pdf` is the
[published PDF](https://joss.theoj.org/papers/10.21105/joss.02527.pdf).

To build the PDF from the source files, run this command in this directory.
The command replaces `paper.pdf`.

```bash
docker run --rm -v "$PWD":/data -u "$(id -u):$(id -g)" \
  -e JOURNAL=joss openjournals/inara -o pdf paper.md
```

See the [JOSS paper instructions](https://joss.readthedocs.io/en/latest/paper.html#checking-that-your-paper-compiles).
