# Instructions for coding agents

This repository holds the examples gallery for [RxInfer.jl](https://github.com/ReactiveBayes/RxInfer.jl), published at https://examples.rxinfer.com. Each example is a Jupyter notebook that the build runs and turns into a page of the site.

Before you write, change or review an example, read [`docs/src/how_to_contribute.md`](docs/src/how_to_contribute.md). It is the source of truth; this file only points out what agents most often get wrong. Build details are in [`docs/src/how_build_works.md`](docs/src/how_build_works.md).

## Layout

- `examples/<Category>/<Example name>/`: one folder per example, with the notebook, `meta.jl`, `Project.toml` and any data files.
- `docs/example_template/`: a template example to copy when you start a new one.
- `docs/src/`: the pages of the site, including the contribution guide.
- `interactive/`: examples that cannot be built statically.

## Writing an example

- Start from `docs/example_template/`. The first cell holds only `# <title>`. The sections that follow are Problem, Approach, Model and inference in RxInfer, Results, Limitations and alternatives, and References ([Notebook Guidelines](docs/src/how_to_contribute.md#notebook-guidelines)).
- Write a tutorial for a reader who is new to the problem. Open with the problem, not with implementation details, and explain every technical term on first use ([Writing style](docs/src/how_to_contribute.md#writing-style), [Code and narrative](docs/src/how_to_contribute.md#code-and-narrative)).
- Leave no chat or changelog phrases in the text ("Sure! Here is", "as requested", "now uses"). The notebook is read as a tutorial, not as a record of the session that wrote it.
- Every number and claim in the text must come from running the notebook. Do not report results you have not seen.
- Keep the `meta.jl` description to 2 to 3 plain sentences: the problem, the method and the result. No node names, feature lists, accuracy numbers or superlatives ([Metadata Requirements](docs/src/how_to_contribute.md#metadata-requirements)).
- Keep the code self-contained: no `include()` and no external Julia files. Use Plots.jl for figures, and fix random seeds with a `StableRNG`, as the template does.
- Follow the [math formatting rules](docs/src/how_to_contribute.md#mathematical-content): no space after an opening `$$` or `$`, and none before the closing one.

## Checking your work

See [Testing Your Example](docs/src/how_to_contribute.md#testing-your-example) for the setup these commands need.

```bash
make examples FILTER="Example name"   # build the examples whose notebook name contains this text
make docs                             # build the site; needs node on the PATH
```

A passing build shows that the notebook runs. To check that it reads well, go through the [review checklist](docs/src/how_to_contribute.md#review-checklist), and copy it into the pull request description.
