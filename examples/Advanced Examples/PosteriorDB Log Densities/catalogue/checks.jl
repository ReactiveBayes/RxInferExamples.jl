using Test, Random, RxInfer, LogDensityProblems, Enzyme
include("PosteriorDBModels.jl")
include("inputs.jl")
using .PosteriorDBModels

# Independent formulas derived from the pinned Stan programs linked in catalogue.csv.
# No reference calls the exported model or the production density implementation.
normal_lp(x, mu, sigma) = -log(sigma) - log(2pi) / 2 - ((x - mu) / sigma)^2 / 2
cauchy_lp(x, scale) = -log(pi * scale) - log1p((x / scale)^2)
softplus(x) = max(x, 0) + log1p(exp(-abs(x)))

function reference(id, data, x)
    if startswith(id, "eight_schools-")
        n = length(data["y"])
        latent, mu, logtau = x[1:n], x[n + 1], x[n + 2]
        tau = exp(logtau)
        nc = endswith(id, "noncentered")
        lp = normal_lp(mu, 0, 5) + cauchy_lp(tau, 5) + logtau
        for i in 1:n
            lp += nc ? normal_lp(latent[i], 0, 1) : normal_lp(latent[i], mu, tau)
            lp += normal_lp(data["y"][i], nc ? mu + tau * latent[i] : latent[i], data["sigma"][i])
        end
        return lp
    elseif startswith(id, "radon_")
        j = data["J"]
        z, mu, logsa, logsy = x[1:j], x[j + 1], x[j + 2], x[j + 3]
        sa, sy = exp(logsa), exp(logsy)
        lp = normal_lp(mu, 0, 10) + normal_lp(sa, 0, 1) + normal_lp(sy, 0, 1) + logsa + logsy
        lp += sum(normal_lp(a, 0, 1) for a in z)
        return lp + sum(
            normal_lp(y, mu + sa * z[g], sy)
                for (y, g) in zip(data["log_radon"], data["county_idx"])
        )
    elseif startswith(id, "wells_")
        # Flat coefficient priors contribute zero, matching the Stan program.
        eta = x[1] .+ data["X"] * x[2:end]
        return sum(y == 1 ? -softplus(-e) : -softplus(e) for (y, e) in zip(data["switched"], eta))
    elseif startswith(id, "Rate_2")
        lp = zero(eltype(x))
        for (u, n, k) in zip(x, (data["n1"], data["n2"]), (data["k1"], data["k2"]))
            # Beta(1,1), binomial coefficient, and logit Jacobian, in log space.
            lp += log(binomial(n, k)) - (k + 1) * softplus(-u) - (n - k + 1) * softplus(u)
        end
        return lp
    elseif id == "arma-arma11"
        mu, phi, theta, logsigma = x
        sigma = exp(logsigma)
        lp = normal_lp(mu, 0, 10) + normal_lp(phi, 0, 2) + normal_lp(theta, 0, 2) + cauchy_lp(sigma, 2.5) + logsigma
        y = data["y"]
        residual = y[1] - mu * (1 + phi)
        lp += normal_lp(residual, 0, sigma)
        for i in 2:length(y)
            residual = y[i] - mu - phi * y[i - 1] - theta * residual
            lp += normal_lp(residual, 0, sigma)
        end
        return lp
    end
    error("No independent reference for $id")
end

function check_case(example, points)
    before_data = deepcopy(example.input)
    spec = specification(example.id, example.input)
    density = logdensity_model(spec.generator; spec.data, spec.parameters, spec.transforms)
    @test LogDensityProblems.dimension(density) == length(example.point)
    for x in points
        before_x = copy(x)
        expected = reference(example.id, example.input, x)
        # A logit near +15 becomes a probability within 3e-7 of one. Rounding
        # that probability affects its log complement by about 1e-9; keep the
        # independent log-space oracle and allow this Float64 transform error.
        value_atol = startswith(example.id, "Rate_2") ? 2.0e-8 : 2.0e-10
        @test LogDensityProblems.logdensity(density, x) ≈ expected rtol = 2.0e-12 atol = value_atol
        gradient = zero(x)
        _, value = Enzyme.autodiff(
            Enzyme.ReverseWithPrimal, LogDensityProblems.logdensity,
            Enzyme.Active, Enzyme.Const(density), Enzyme.Duplicated(x, gradient)
        )
        @test value ≈ expected rtol = 2.0e-12 atol = value_atol
        fd = map(eachindex(x)) do i
            h = cbrt(eps(Float64)) * max(1, abs(x[i]))
            a, b = copy(x), copy(x)
            a[i] += h
            b[i] -= h
            (reference(example.id, example.input, a) - reference(example.id, example.input, b)) / (2h)
        end
        @test maximum(abs.(gradient - fd) ./ max.(1, abs.(gradient), abs.(fd))) < 5.0e-7
        @test x == before_x
    end
    return @test example.input == before_data
end

println(
    "Julia ", VERSION, "; RxInfer ", pkgversion(RxInfer), "; Enzyme ", pkgversion(Enzyme),
    "; TransformVariables ", pkgversion(PosteriorDBModels.TransformVariables)
)
println("RxInfer source: ", pathof(RxInfer))
@testset "PosteriorDB representative models" begin
    ids = posterior_ids()
    @test length(ids) == length(unique(ids)) == 100
    for id in ids
        @test hasmethod(
            PosteriorDBModels.port_spellings,
            Tuple{Val{PosteriorDBModels.NATIVE_NAMES[id]}, AbstractDict}
        )
    end
    @test_throws ArgumentError specification("missing-posterior", Dict{String, Any}())
    rng = MersenneTwister(9182)
    for example in example_inputs()
        points = [0.4 .* randn(rng, length(example.point)) for _ in 1:6]
        if startswith(example.id, "Rate_2")
            append!(points, [[-15.0, 15.0], [15.0, -15.0]])
        elseif startswith(example.id, "wells_")
            append!(points, [[1000.0, 0.0], [-1000.0, 0.0]])
        end
        @testset "$(example.id)" check_case(example, points)
    end
    # Small data size changes exercise graph construction without requiring
    # the complete original datasets.
    # Hyperparameters remain runtime model inputs; all fixtures are supplied locally.
    for n in (1, 9)
        for id in ("eight_schools-eight_schools_noncentered", "arma-arma11")
            input = Dict{String, Any}("y" => randn(rng, n), "sigma" => 0.8 .+ rand(rng, n))
            dimension = startswith(id, "eight") ? n + 2 : 4
            example = (; id, input, point = zeros(dimension))
            @testset "$id N=$n" check_case(example, [0.2 .* randn(rng, dimension) for _ in 1:3])
        end
    end
end
