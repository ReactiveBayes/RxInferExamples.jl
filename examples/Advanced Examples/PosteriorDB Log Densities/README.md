# PosteriorDB log-density examples

Open `PosteriorDB Log Densities.ipynb` for a self-contained walkthrough of eight
schools, binomial regression, and ARMA. The separate `catalogue/` library contains
100 native adapters and a complete 148-entry PosteriorDB inventory.

This contribution needs the optional log-density backend in
[RxInfer PR #713](https://github.com/ReactiveBayes/RxInfer.jl/pull/713), including
native `BinomialLogit`. The tested backend is commit
[`dc0b215`](https://github.com/nsiccha/RxInfer.jl/commit/dc0b215389d40fd9b40185c38fac6a0ff20db32a)
(version 6.2.6) on the pull request's branch. Its runtime code is the same as
`03c8bfe`, the commit named in the catalogue. It is not yet in a registered
release, so a registered RxInfer installation alone is not sufficient. Check out
that commit and prepare a separate environment:

```sh
git clone https://github.com/nsiccha/RxInfer.jl RxInfer.jl
git -C RxInfer.jl checkout dc0b215389d40fd9b40185c38fac6a0ff20db32a
julia --startup-file=no setup.jl RxInfer.jl /path/to/example-env
julia --startup-file=no --project=/path/to/example-env catalogue/runtests.jl
```

From the repository root, render only this notebook with the existing builder:

```sh
julia --project=examples examples/make.jl --workers=1 --environment=/path/to/example-env PosteriorDB
```

Use the same Julia version for setup, checks, and rendering. With Juliaup,
`JULIAUP_CHANNEL=1.13.1` selects the tested runtime for the renderer's child
processes too; passing `+1.13.1` only to the outer command does not do that.

The notebook has no `include` calls and can also run in Jupyter. Its project uses
`own_environment = true` because the required RxInfer floor differs from the
other notebooks' exact shared compat entries. A version floor alone does not
identify the unreleased backend; use the stated commit.
The repository's default build and CI resolve registered dependencies, so they
remain dependent on a release containing the backend. The focused build above
is separate evidence; it does not establish default CI acceptance.

The checks cover the six representative models in `catalogue/inputs.jl` and all
five binomial models, with independent values, gradients, changed graph sizes,
and the three small canonical binomial datasets. They do not rerun every
catalogue entry or measure performance. Mixture and simplex additions need later
backend features and are outside this contribution.
