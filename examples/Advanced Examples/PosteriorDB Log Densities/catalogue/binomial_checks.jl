# Independent density and gradient checks for the five binomial models.
module RxInferBinomialChecks

using Test, Random, LogDensityProblems, Enzyme
include("PosteriorDBModels.jl")
using .PosteriorDBModels
include("binomial_data.jl")

softplus(x) = max(x, 0) + log1p(exp(-abs(x)))
normal_lp(x, mu, sigma) = -log(sigma) - log(2pi) / 2 - ((x - mu) / sigma)^2 / 2
cauchy_lp(x) = -log(pi) - log1p(x^2)
logfactorial(n) = sum(log, 1:n; init = 0.0)
binomial_lp(k, n, eta) = logfactorial(n) - logfactorial(k) - logfactorial(n - k) -
    k * softplus(-eta) - (n - k) * softplus(eta)

# Fixed normalizer log(Gamma(0.001)), independently evaluated. All parameter
# dependence below is explicit; the reference never calls a production logpdf.
const LOG_GAMMA_SHAPE = 6.907178885383854
gamma_lp(tau) = 0.001 * log(0.001) - LOG_GAMMA_SHAPE + (0.001 - 1) * log(tau) - 0.001 * tau
inverse_gamma_lp(s) = 0.001 * log(0.001) - LOG_GAMMA_SHAPE - (0.001 + 1) * log(s) - 0.001 / s
logistic(x) = x >= 0 ? inv(1 + exp(-x)) : exp(x) / (1 + exp(x))

function reference(name, args, q)
    if name == "GLMBinomial"
        alpha, beta1, beta2 = q
        year = args["year"]
        eta = alpha .+ beta1 .* year .+ beta2 .* year .^ 2
        return sum(normal_lp(x, 0, 100) for x in q) +
            sum(binomial_lp(k, n, e) for (k, n, e) in zip(args["counts"], args["trials"], eta))
    elseif name == "SurgicalModel"
        mu, logvariance = q[1:2]
        variance = exp(logvariance)
        b = q[3:end]
        return normal_lp(mu, 0, 1000) + inverse_gamma_lp(variance) + logvariance +
            sum(normal_lp(x, mu, sqrt(variance)) for x in b) +
            sum(binomial_lp(k, n, e) for (k, n, e) in zip(args["r"], args["n"], b))
    end
    alpha0, alpha1, alpha12, alpha2 = q[1:4]
    scale, latent = exp(q[5]), q[6:end]
    original = name == "Seeds"
    sd = original ? inv(sqrt(scale)) : scale
    effects = name == "SeedsCentered" ? latent .- sum(latent) / length(latent) : latent
    eta = alpha0 .+ alpha1 .* args["x1"] .+ alpha2 .* args["x2"] .+
        alpha12 .* args["x1"] .* args["x2"] .+ effects
    return sum(normal_lp(x, 0, original ? 1000 : 1) for x in q[1:4]) +
        (original ? gamma_lp(scale) : cauchy_lp(scale)) + q[5] +
        sum(normal_lp(x, 0, sd) for x in latent) +
        sum(binomial_lp(k, n, e) for (k, n, e) in zip(args["n"], args["N"], eta))
end

function reference_gradient(name, args, q)
    if name == "GLMBinomial"
        year = args["year"]
        eta = q[1] .+ q[2] .* year .+ q[3] .* year .^ 2
        score = args["counts"] .- args["trials"] .* logistic.(eta)
        return -q ./ 10000 .+ [sum(score), sum(score .* year), sum(score .* year .^ 2)]
    elseif name == "SurgicalModel"
        mu, logvariance = q[1:2]
        variance, b = exp(logvariance), q[3:end]
        residual = b .- mu
        score = args["r"] .- args["n"] .* logistic.(b)
        return [
            -mu / 1000000 + sum(residual) / variance;
            -0.001 + 0.001 / variance - length(b) / 2 + sum(abs2, residual) / (2variance);
            -residual ./ variance .+ score
        ]
    end
    original = name == "Seeds"
    scale, latent = exp(q[5]), q[6:end]
    variance = original ? inv(scale) : scale^2
    effects = name == "SeedsCentered" ? latent .- sum(latent) / length(latent) : latent
    x1, x2 = args["x1"], args["x2"]
    eta = q[1] .+ q[2] .* x1 .+ q[4] .* x2 .+ q[3] .* x1 .* x2 .+ effects
    score = args["n"] .- args["N"] .* logistic.(eta)
    fixed = -q[1:4] ./ (original ? 1000000 : 1) .+
        [sum(score), sum(score .* x1), sum(score .* x1 .* x2), sum(score .* x2)]
    scale_gradient = original ? 0.001 - 0.001scale + length(latent) / 2 - scale * sum(abs2, latent) / 2 :
        1 - 2scale^2 / (1 + scale^2) - length(latent) + sum(abs2, latent) / scale^2
    centered_score = name == "SeedsCentered" ? score .- sum(score) / length(score) : score
    return [fixed; scale_gradient; -latent ./ variance .+ centered_score]
end

function check_model(name, args, dimension, rng)
    original_args = deepcopy(args)
    spec = last(only(PosteriorDBModels.port_spellings(Val(Symbol(name)), args)))
    density = PosteriorDBModels.logdensity_model(spec.generator; spec.data, spec.parameters, spec.transforms)
    @test LogDensityProblems.dimension(density) == dimension
    points = [0.3 .* randn(rng, dimension) for _ in 1:6]
    # Test saturated predictors without saturating an intermediate probability.
    for sign in (-1, 1)
        q = zeros(dimension)
        if name == "SurgicalModel"
            q[3:end] .= sign * 1000
        else
            q[1] = sign * 1000
        end
        push!(points, q)
    end
    for q in points
        old_q = copy(q)
        gradient = zero(q)
        _, value = Enzyme.autodiff(
            ReverseWithPrimal, LogDensityProblems.logdensity,
            Active, Const(density), Duplicated(q, gradient)
        )
        @test isfinite(value)
        @test value ≈ reference(name, original_args, q) rtol = 3.0e-12 atol = 2.0e-8
        @test LogDensityProblems.logdensity(density, q) ≈ value
        analytic = reference_gradient(name, original_args, q)
        @test maximum(abs.(gradient - analytic) ./ max.(1, abs.(gradient), abs.(analytic))) < 3.0e-11
        if maximum(abs, q) < 100
            fd = map(eachindex(q)) do i
                h = cbrt(eps(Float64)) * max(1, abs(q[i]))
                plus, minus = copy(q), copy(q)
                plus[i] += h
                minus[i] -= h
                (reference(name, original_args, plus) - reference(name, original_args, minus)) / (2h)
            end
            @test maximum(abs.(gradient - fd) ./ max.(1, abs.(gradient), abs.(fd))) < 3.0e-6
        end
        @test q == old_q

    end
    @test args == original_args
    before = LogDensityProblems.logdensity(density, first(points))
    for input in values(args)
        input isa AbstractVector && !isempty(input) && (input[1] += 1)
    end
    return @test LogDensityProblems.logdensity(density, first(points)) == before
end

println(
    "BINOMIAL_SOURCES RxInfer=", pathof(PosteriorDBModels.RxInfer),
    " version=", pkgversion(PosteriorDBModels.RxInfer), " Enzyme=", pkgversion(Enzyme), " Julia=", VERSION
)
@testset "Native BinomialLogit PosteriorDB models" begin
    rng = MersenneTwister(9182)
    for n in (1, 5, 129)
        totals = [i % 4 == 1 ? 0 : i % 4 == 2 ? 1 : 7 for i in 1:n]
        successes = [i % 3 == 0 ? totals[i] : i % 3 == 1 ? 0 : min(2, totals[i]) for i in 1:n]
        for name in ("GLMBinomial", "SurgicalModel", "Seeds", "SeedsCentered", "SeedsStanified")
            args, dimension = if name == "GLMBinomial"
                (Dict("counts" => copy(successes), "trials" => copy(totals), "year" => sin.(1:n)), 3)
            elseif name == "SurgicalModel"
                (Dict("r" => copy(successes), "n" => copy(totals)), n + 2)
            else
                (
                    Dict(
                        "n" => copy(successes), "N" => copy(totals),
                        "x1" => Float64.(isodd.(1:n)), "x2" => cos.(1:n)
                    ), n + 5,
                )
            end
            @test Symbol(name) in values(PosteriorDBModels.NATIVE_NAMES)
            @testset "$name N=$n" check_model(name, args, dimension, rng)
        end
    end
    for (name, args, dimension) in (
            ("GLMBinomial", glm_binomial_data(), 3),
            ("SurgicalModel", surgical_data(), 14),
            ("Seeds", seeds_data(), 26),
            ("SeedsCentered", seeds_data(), 26),
            ("SeedsStanified", seeds_data(), 26),
        )
        @testset "$name full pinned data" check_model(name, args, dimension, rng)
    end
end

end
