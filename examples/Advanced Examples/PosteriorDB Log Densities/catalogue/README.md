# Native PosteriorDB model catalogue

`catalogue.csv` maps all 148 entries in PosteriorDB revision
`91027f9cdd13b7e76283fec3f2898f59d4b83ec4` to their original Stan programs and,
for the 100 included entries, a native adapter under `models/`. Several datasets
share a Stan program; there are 79 distinct programs and 79 model bodies. Each
body uses its own predictors and priors, with broadcasted scalar distributions
and native multivariate variables and matrix products. Statistical semantics
follow Stan; model syntax follows RxInfer. Scalar-variable groups use `vcat` to
form vector-valued nodes, and `getindex` supplies native scalar selectors. The current numerical coverage and required backend
changes are recorded in [`VALIDATION.md`](VALIDATION.md).

```julia
using RxInfer, LogDensityProblems
include("PosteriorDBModels.jl")
using .PosteriorDBModels
spec = specification("Rate_2_data-Rate_2_model",
    Dict("k1" => 3, "n1" => 10, "k2" => 8, "n2" => 12))
density = logdensity_model(spec.generator; spec.data, spec.parameters, spec.transforms)
LogDensityProblems.logdensity(density, zeros(LogDensityProblems.dimension(density)))
```

Inputs are ordinary Julia values in a dictionary with string keys. Each adapter
declares the fields and prepared matrices it needs. NES inputs use `partyid7`;
the four `kidiq_with_mom_work` inputs use `kid_score`. `inputs.jl` gives complete
small examples, including distance scaling for Wells. Follow the linked Stan
transformed-data block for other datasets. No private harness, Wren installation,
data downloader, or benchmark package is needed.

The parameter vector follows `spec.parameters`, with arrays in column-major
order. Positive scales use `exp`; bounded scalars use TransformVariables. Each
transform contributes its log absolute Jacobian. Normal/Cauchy factors on
positive parameters retain the untruncated Stan constant. `Uninformative()`
marks an original flat prior. Surgical uses `sigmasq`, its canonical variance
coordinate; Seeds retains the original coefficient order and Gamma rate-to-scale
conversion. Generated quantities are not part of these targets.

Run `runtests.jl` in the environment prepared by the parent directory's setup.
The representative checks cover centered/noncentered schools, noncentered radon,
Wells, two binomial rates, and ARMA. The binomial checks cover GLM, Surgical, and
the three Seeds variants against independent formulas, including full original
datasets and extreme logits. Registry membership checks cover all 100 names;
they do not establish numerical correctness for the remaining entries.

The pinned PosteriorDB source and selected public data are distributed under
the notice in `LICENSE.posteriordb`. `provenance.json` records source revisions
and hashes. All runtime dependencies are declared in the parent Project.toml.

Only the frozen posterior settings are supported: `prior_only = 0` for Diamonds
and acceleration splines, Weibull growth (`growthmodel_id = 1`) for the loss
curve, and the linear Prophet trend. The adapters reject other switch settings.
The model bodies contain no behavior switches or hand-written running sums.
