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

@model function rate_posterior_predictive(k1, n1, k2, n2)
    theta ~ Beta(1.0, 1.0)
    k1 ~ Binomial(n1, theta)
    k2 ~ Binomial(n2, theta)
end

@model function rate_prior_predictive(k, n)
    theta ~ Beta(1.0, 1.0)
    thetaprior ~ Beta(1.0, 1.0)
    k ~ Binomial(n, theta)
end

function port_spellings(::Val{:Rate1}, args)
    generator = rate_one(; n = Int(arg(args, "n")))
    return [
        "" => (;
            generator, data = (; k = Int(arg(args, "k"))),
            parameters = (:theta,), transforms = (theta = TransformVariables.as(Real, 0.0, 1.0),),
        ),
    ]
end

function port_spellings(::Val{:Rate2}, args)
    generator = rate_difference(; n1 = Int(arg(args, "n1")), n2 = Int(arg(args, "n2")))
    return [
        "" => (;
            generator, data = (; k1 = Int(arg(args, "k1")), k2 = Int(arg(args, "k2"))),
            parameters = (:theta1, :theta2), transforms = (theta1 = TransformVariables.as(Real, 0.0, 1.0), theta2 = TransformVariables.as(Real, 0.0, 1.0)),
        ),
    ]
end

function port_spellings(::Val{:Rate3}, args)
    generator = rate_common(; n1 = Int(arg(args, "n1")), n2 = Int(arg(args, "n2")))
    return [
        "" => (;
            generator, data = (; k1 = Int(arg(args, "k1")), k2 = Int(arg(args, "k2"))),
            parameters = (:theta,), transforms = (theta = TransformVariables.as(Real, 0.0, 1.0),),
        ),
    ]
end

function port_spellings(::Val{:Rate4}, args)
    generator = rate_prior_predictive(; n = Int(arg(args, "n")))
    return [
        "" => (;
            generator, data = (; k = Int(arg(args, "k"))),
            parameters = (:theta, :thetaprior), transforms = (theta = TransformVariables.as(Real, 0.0, 1.0), thetaprior = TransformVariables.as(Real, 0.0, 1.0)),
        ),
    ]
end

function port_spellings(::Val{:Rate5}, args)
    generator = rate_posterior_predictive(; n1 = Int(arg(args, "n1")), n2 = Int(arg(args, "n2")))
    return [
        "" => (;
            generator, data = (; k1 = Int(arg(args, "k1")), k2 = Int(arg(args, "k2"))),
            parameters = (:theta,), transforms = (theta = TransformVariables.as(Real, 0.0, 1.0),),
        ),
    ]
end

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

function port_spellings(::Val{:GLMPoisson}, args)
    counts, year = Int.(arg(args, "counts")), Float64.(arg(args, "year"))
    transforms = (
        alpha = TransformVariables.as(Real, -20.0, 20.0),
        beta1 = TransformVariables.as(Real, -10.0, 10.0),
        beta2 = TransformVariables.as(Real, -10.0, 10.0),
        beta3 = TransformVariables.as(Real, -10.0, 10.0),
    )
    return [
        "" => (;
            generator = bounded_poisson(; year, N = length(counts)), data = (; counts),
            parameters = (:alpha, :beta1, :beta2, :beta3), transforms,
        ),
    ]
end

function port_spellings(::Val{:GLMMPoisson}, args)
    counts, year = Int.(arg(args, "counts")), Float64.(arg(args, "year"))
    transforms = (
        alpha = TransformVariables.as(Real, -20.0, 20.0),
        beta1 = TransformVariables.as(Real, -10.0, 10.0),
        beta2 = TransformVariables.as(Real, -10.0, 10.0),
        beta3 = TransformVariables.as(Real, -10.0, 10.0),
        sigma = TransformVariables.as(Real, 0.0, 5.0),
    )
    return [
        "" => (;
            generator = bounded_poisson_random_effects(; year, N = length(counts)), data = (; counts),
            parameters = (:alpha, :beta1, :beta2, :beta3, :eps, :sigma), transforms,
        ),
    ]
end
