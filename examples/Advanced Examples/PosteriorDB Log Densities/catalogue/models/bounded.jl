# Native model definitions and their explicit parameter/transform specifications.
# Native posterior factors and explicit library support transforms. Generated
# predictive quantities in Rate4/Rate5 do not change their MCMC target.
@model function rate_one(k, n)
    theta ~ Beta(1.0, 1.0)
    k ~ Binomial(n, theta)
end

@model function rate_difference(k1, n1, k2, n2)
    theta1 ~ Beta(1.0, 1.0)
    theta2 ~ Beta(1.0, 1.0)
    delta := theta1 - theta2
    k1 ~ Binomial(n1, theta1)
    k2 ~ Binomial(n2, theta2)
end

@model function rate_common(k1, n1, k2, n2)
    theta ~ Beta(1.0, 1.0)
    k1 ~ Binomial(n1, theta)
    k2 ~ Binomial(n2, theta)
end

@model function rate_prior_predictive(k, n)
    theta ~ Beta(1.0, 1.0)
    thetaprior ~ Beta(1.0, 1.0)
    k ~ Binomial(n, theta)
end

function rate_spec(model, args, parameters, paired)
    generator, data = if paired
        model(; n1 = Int(arg(args, "n1")), n2 = Int(arg(args, "n2"))),
            (; k1 = Int(arg(args, "k1")), k2 = Int(arg(args, "k2")))
    else
        model(; n = Int(arg(args, "n"))), (; k = Int(arg(args, "k")))
    end
    transforms = (; (name => TransformVariables.as(Real, 0.0, 1.0) for name in parameters)...)
    return ["" => (; generator, data, parameters, transforms)]
end
port_spellings(::Val{:Rate1}, args) = rate_spec(rate_one, args, (:theta,), false)
port_spellings(::Val{:Rate2}, args) = rate_spec(rate_difference, args, (:theta1, :theta2), true)
port_spellings(::Val{:Rate3}, args) = rate_spec(rate_common, args, (:theta,), true)
port_spellings(::Val{:Rate4}, args) = rate_spec(rate_prior_predictive, args, (:theta, :thetaprior), false)
port_spellings(::Val{:Rate5}, args) = rate_spec(rate_common, args, (:theta,), true)

@model function bounded_poisson(counts, year, N)
    # Stan's implicit uniform target omits the normalization constants.
    alpha ~ Uninformative()
    beta1 ~ Uninformative()
    beta2 ~ Uninformative()
    beta3 ~ Uninformative()
    for i in 1:N
        eta[i] := alpha + beta1 * year[i] + beta2 * year[i]^2 + beta3 * year[i]^3
        rate[i] := exp(eta[i])
        counts[i] ~ Poisson(rate[i])
    end
end

@model function bounded_poisson_random_effects(counts, year, N)
    alpha ~ Uniform(-20.0, 20.0)
    beta1 ~ Uniform(-10.0, 10.0)
    beta2 ~ Uniform(-10.0, 10.0)
    beta3 ~ Uniform(-10.0, 10.0)
    sigma ~ Uniform(0.0, 5.0)
    for i in 1:N
        eps[i] ~ Normal(mean = 0.0, var = sigma^2)
        eta[i] := alpha + beta1 * year[i] + beta2 * year[i]^2 + beta3 * year[i]^3 + eps[i]
        rate[i] := exp(eta[i])
        counts[i] ~ Poisson(rate[i])
    end
end

function bounded_poisson_spec(model, args, random_effects)
    counts, year = Int.(arg(args, "counts")), Float64.(arg(args, "year"))
    transforms = (
        alpha = TransformVariables.as(Real, -20.0, 20.0),
        beta1 = TransformVariables.as(Real, -10.0, 10.0),
        beta2 = TransformVariables.as(Real, -10.0, 10.0),
        beta3 = TransformVariables.as(Real, -10.0, 10.0),
    )
    parameters = (:alpha, :beta1, :beta2, :beta3)
    if random_effects
        parameters = (parameters..., :eps, :sigma)
        transforms = (; transforms..., sigma = TransformVariables.as(Real, 0.0, 5.0))
    end
    return ["" => (; generator = model(; year, N = length(counts)), data = (; counts), parameters, transforms)]
end
port_spellings(::Val{:GLMPoisson}, args) = bounded_poisson_spec(bounded_poisson, args, false)
port_spellings(::Val{:GLMMPoisson}, args) = bounded_poisson_spec(bounded_poisson_random_effects, args, true)
