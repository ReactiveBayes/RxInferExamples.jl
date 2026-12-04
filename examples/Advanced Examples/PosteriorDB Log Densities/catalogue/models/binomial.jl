# Native model definitions and their explicit parameter/transform specifications.
# Native BinomialLogit factors preserve the logit predictor even at extreme
# values. These models require the RxInfer BinomialLogit backend extension.
@model function binomial_regression(counts, trials, year, N)
    alpha ~ Normal(mean = 0.0, var = 10000.0)
    beta1 ~ Normal(mean = 0.0, var = 10000.0)
    beta2 ~ Normal(mean = 0.0, var = 10000.0)
    for i in 1:N
        eta[i] := alpha + beta1 * year[i] + beta2 * year[i]^2
        counts[i] ~ BinomialLogit(trials[i], eta[i])
    end
end

function port_spellings(::Val{:GLMBinomial}, args)
    counts = Int.(arg(args, "counts"))
    trials = Int.(arg(args, "trials"))
    year = Float64.(arg(args, "year"))
    return [
        "" => (;
            generator = binomial_regression(; trials, year, N = length(counts)),
            data = (; counts), parameters = (:alpha, :beta1, :beta2), transforms = (;),
        ),
    ]
end

@model function surgical_mortality(r, n, N)
    local b
    mu ~ Normal(mean = 0.0, var = 1000000.0)
    sigmasq ~ InverseGamma(0.001, 0.001)
    for i in 1:N
        b[i] ~ Normal(mean = mu, var = sigmasq)
        r[i] ~ BinomialLogit(n[i], b[i])
    end
end

function port_spellings(::Val{:SurgicalModel}, args)
    r, n = Int.(arg(args, "r")), Int.(arg(args, "n"))
    generator = surgical_mortality(; n, N = length(r))
    return ["" => (; generator, data = (; r), parameters = (:mu, :sigmasq, :b), transforms = (sigmasq = exp,))]
end

# Some Wren drafts use precision = 1 / sigmasq. In log coordinates this is
# exactly a sign reversal with unit absolute Jacobian, including the gradient.
# Return fresh records; never mutate the shared benchmark input.

@model function seeds_original(n, trials, x1, x2, x1x2, I)
    local b
    alpha0 ~ Normal(mean = 0.0, var = 1000000.0)
    alpha1 ~ Normal(mean = 0.0, var = 1000000.0)
    alpha12 ~ Normal(mean = 0.0, var = 1000000.0)
    alpha2 ~ Normal(mean = 0.0, var = 1000000.0)
    # Stan's Gamma uses rate; Distributions.Gamma's second argument is scale.
    tau ~ Gamma(0.001, 1000.0)
    for i in 1:I
        b[i] ~ Normal(mean = 0.0, var = 1 / tau)
        eta[i] := alpha0 + alpha1 * x1[i] + alpha2 * x2[i] + alpha12 * x1x2[i] + b[i]
        n[i] ~ BinomialLogit(trials[i], eta[i])
    end
end

@model function seeds_stanified(n, trials, x1, x2, x1x2, I)
    local b
    alpha0 ~ Normal(mean = 0.0, var = 1.0)
    alpha1 ~ Normal(mean = 0.0, var = 1.0)
    alpha12 ~ Normal(mean = 0.0, var = 1.0)
    alpha2 ~ Normal(mean = 0.0, var = 1.0)
    sigma ~ Cauchy(0.0, 1.0)
    for i in 1:I
        b[i] ~ Normal(mean = 0.0, var = sigma^2)
        eta[i] := alpha0 + alpha1 * x1[i] + alpha2 * x2[i] + alpha12 * x1x2[i] + b[i]
        n[i] ~ BinomialLogit(trials[i], eta[i])
    end
end

@model function seeds_centered(n, trials, x1, x2, x1x2, I)
    local c, b
    alpha0 ~ Normal(mean = 0.0, var = 1.0)
    alpha1 ~ Normal(mean = 0.0, var = 1.0)
    alpha12 ~ Normal(mean = 0.0, var = 1.0)
    alpha2 ~ Normal(mean = 0.0, var = 1.0)
    sigma ~ Cauchy(0.0, 1.0)
    c ~ MvNormalMeanScalePrecision(zeros(I), 1 / sigma^2)
    mean_c := mean(c)
    for i in 1:I
        b[i] := getindex(c, i) - mean_c
        eta[i] := alpha0 + alpha1 * x1[i] + alpha2 * x2[i] + alpha12 * x1x2[i] + b[i]
        n[i] ~ BinomialLogit(trials[i], eta[i])
    end
end

function seeds_spec(model, args, latent, scale)
    n, trials = Int.(arg(args, "n")), Int.(arg(args, "N"))
    x1, x2 = Float64.(arg(args, "x1")), Float64.(arg(args, "x2"))
    # The pinned Stan programs declare this as transformed data.
    x1x2 = x1 .* x2
    return [
        "" => (;
            generator = model(; trials, x1, x2, x1x2, I = length(n)), data = (; n),
            parameters = (:alpha0, :alpha1, :alpha12, :alpha2, scale, latent),
            transforms = (; scale => exp),
        ),
    ]
end

port_spellings(::Val{:Seeds}, args) = seeds_spec(seeds_original, args, :b, :tau)
port_spellings(::Val{:SeedsCentered}, args) = seeds_spec(seeds_centered, args, :c, :sigma)
port_spellings(::Val{:SeedsStanified}, args) = seeds_spec(seeds_stanified, args, :b, :sigma)
