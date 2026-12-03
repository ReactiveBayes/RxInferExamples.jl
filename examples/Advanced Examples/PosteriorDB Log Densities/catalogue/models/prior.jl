# Native model definitions and their explicit parameter/transform specifications.
@model function pilots_hierarchy(y, group_id, scenario_id, n_groups, n_scenarios, N)
    local a, b
    mu_a ~ Normal(mean = 0.0, var = 1.0)
    mu_b ~ Normal(mean = 0.0, var = 1.0)
    sigma_a ~ Uninformative()
    sigma_b ~ Uninformative()
    sigma_y ~ Uninformative()
    for j in 1:n_groups
        a[j] ~ Normal(mean = 10 * mu_a, var = sigma_a^2)
    end
    for j in 1:n_scenarios
        b[j] ~ Normal(mean = 10 * mu_b, var = sigma_b^2)
    end
    for i in 1:N
        mu[i] := a[group_id[i]] + b[scenario_id[i]]
        y[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end
function port_spellings(::Val{:Pilots}, args)
    y = Float64.(arg(args, "y"))
    fields = (;
        (
            Symbol(k) => arg(args, k) for k in
                ("group_id", "scenario_id", "n_groups", "n_scenarios")
        )...,
    )
    transforms = (;
        (
            s => TransformVariables.as(Real, 0.0, 100.0)
                for s in (:sigma_a, :sigma_b, :sigma_y)
        )...,
    )
    return [
        "" => (;
            generator = pilots_hierarchy(; fields..., N = length(y)), data = (; y),
            parameters = (:a, :b, :mu_a, :mu_b, :sigma_a, :sigma_b, :sigma_y), transforms,
        ),
    ]
end

@model function diamonds_regression(y, Xc, N, K, prior_only, intercept_prior, sigma_prior)
    local b, partial
    Intercept ~ intercept_prior
    sigma ~ sigma_prior
    for k in 1:K
        b[k] ~ Normal(mean = 0.0, var = 1.0)
    end
    if !prior_only
        for i in 1:N
            partial[i, 1] := Xc[i, 1] * b[1]
            for k in 2:K
                partial[i, k] := partial[i, k - 1] + Xc[i, k] * b[k]
            end
            mu[i] := Intercept + partial[i, K]
            y[i] ~ Normal(mean = mu[i], var = sigma^2)
        end
    end
end
function port_spellings(::Val{:Diamonds}, args)
    y, Xc = Float64.(arg(args, "y")), Float64.(arg(args, "Xc"))
    prior_only = !iszero(arg(args, "prior_only"))
    priors = (
        intercept_prior = LocationScale(8.0, 10.0, TDist(3.0)),
        sigma_prior = truncated(LocationScale(0.0, 10.0, TDist(3.0)), 0.0, Inf),
    )
    generator = prior_only ? diamonds_regression(; y = nothing, Xc, N = length(y), K = size(Xc, 2), prior_only, priors...) :
        diamonds_regression(; Xc, N = length(y), K = size(Xc, 2), prior_only, priors...)
    return [
        "" => (;
            generator, data = prior_only ? (;) : (; y),
            parameters = (:b, :Intercept, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

@model function regularized_horseshoe(
        y, x, N, D, scale_icept, slab_scale,
        tau_prior, lambda_prior, caux_prior
    )
    local z, lambda, beta, partial
    beta0 ~ Normal(mean = 0.0, var = scale_icept^2)
    tau ~ tau_prior
    caux ~ caux_prior
    c2 := slab_scale^2 * caux
    for j in 1:D
        z[j] ~ Normal(mean = 0.0, var = 1.0)
        lambda[j] ~ lambda_prior
        local_scale[j] := sqrt(c2 * lambda[j]^2 / (c2 + tau^2 * lambda[j]^2))
        coefficient_scale[j] := tau * local_scale[j]
        beta[j] := z[j] * coefficient_scale[j]
    end
    for i in 1:N
        partial[i, 1] := x[i, 1] * beta[1]
        for j in 2:D
            partial[i, j] := partial[i, j - 1] + x[i, j] * beta[j]
        end
        eta[i] := beta0 + partial[i, D]
        y[i] ~ BernoulliLogit(eta[i])
    end
end
function horseshoe_spec(args)
    y, x = Int.(arg(args, "y")), Float64.(arg(args, "x"))
    scale_icept, slab_scale = Float64(arg(args, "scale_icept")), Float64(arg(args, "slab_scale"))
    priors = (
        tau_prior = LocationScale(0.0, 2Float64(arg(args, "scale_global")), TDist(Float64(arg(args, "nu_global")))),
        lambda_prior = TDist(Float64(arg(args, "nu_local"))),
        caux_prior = InverseGamma(Float64(arg(args, "slab_df")) / 2, Float64(arg(args, "slab_df")) / 2),
    )
    return [
        "" => (;
            generator = regularized_horseshoe(; x, N = length(y), D = size(x, 2), scale_icept, slab_scale, priors...),
            data = (; y), parameters = (:beta0, :z, :tau, :lambda, :caux), transforms = (tau = exp, lambda = exp, caux = exp),
        ),
    ]
end
port_spellings(::Val{:LogisticRHSOvarian}, args) = horseshoe_spec(args)
port_spellings(::Val{:LogisticRHSProstate}, args) = horseshoe_spec(args)
