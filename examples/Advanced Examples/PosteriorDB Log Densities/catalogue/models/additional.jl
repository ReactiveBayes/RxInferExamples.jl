# Native model definitions and their explicit parameter/transform specifications.
# PosteriorDB: sesame_one_pred_a.stan.
@model function sesame_one_pred_a(watched, encouraged, N)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    for i in 1:N
        mu[i] := beta[1] + beta[2] * encouraged[i]
        watched[i] ~ Normal(mean = mu[i], var = sigma^2)
    end
end
function port_spellings(::Val{:SesameOnePred}, args)
    watched = Float64.(arg(args, "watched"))
    encouraged = Float64.(arg(args, "encouraged"))
    return [
        "" => (;
            generator = sesame_one_pred_a(; encouraged, N = length(watched)),
            data = (; watched), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

@model function bounded_radon_county(y, county, J, N)
    local a
    mu_a ~ Normal(mean = 0.0, var = 1.0)
    sigma_a ~ Uninformative()
    sigma_y ~ Uninformative()
    for j in 1:J
        a[j] ~ Normal(mean = mu_a, var = sigma_a^2)
    end
    for i in 1:N
        y[i] ~ Normal(mean = a[county[i]], var = sigma_y^2)
    end
end
function port_spellings(::Val{:RadonCounty}, args)
    y = Float64.(arg(args, "y"))
    county = Int.(arg(args, "county"))
    J = Int(arg(args, "J"))
    return [
        "" => (;
            generator = bounded_radon_county(; county, J, N = length(y)), data = (; y),
            parameters = (:a, :mu_a, :sigma_a, :sigma_y),
            transforms = (
                sigma_a = TransformVariables.as(Real, 0.0, 100.0),
                sigma_y = TransformVariables.as(Real, 0.0, 100.0),
            ),
        ),
    ]
end

@model function poisson_site_effects(obs, obssite, nsite, N)
    local alpha
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    sd_alpha ~ Uninformative()
    for j in 1:nsite
        alpha[j] ~ Normal(mean = mu_alpha, var = sd_alpha^2)
    end
    for i in 1:N
        rate[i] := exp(alpha[obssite[i]])
        obs[i] ~ Poisson(rate[i])
    end
end
function port_spellings(::Val{:GLMM1}, args)
    obs = Int.(arg(args, "obs"))
    obssite = Int.(arg(args, "obssite"))
    nsite = Int(arg(args, "nsite"))
    return [
        "" => (;
            generator = poisson_site_effects(; obssite, nsite, N = length(obs)), data = (; obs),
            parameters = (:alpha, :mu_alpha, :sd_alpha),
            transforms = (sd_alpha = TransformVariables.as(Real, 0.0, 5.0),),
        ),
    ]
end

@model function dugongs_growth(y, x, N)
    alpha ~ Normal(mean = 0.0, var = 1000000.0)
    beta ~ Normal(mean = 0.0, var = 1000000.0)
    lambda ~ Uniform(0.5, 1.0)
    # Distributions.Gamma's second positional argument is its scale.
    tau ~ Gamma(0.0001, 10000.0)
    for i in 1:N
        mu[i] := alpha - beta * lambda^x[i]
        y[i] ~ Normal(mean = mu[i], var = 1 / tau)
    end
end
function port_spellings(::Val{:Dugongs}, args)
    y = Float64.(arg(args, "y"))
    x = Float64.(arg(args, "x"))
    return [
        "" => (;
            generator = dugongs_growth(; x, N = length(y)), data = (; y),
            parameters = (:alpha, :beta, :lambda, :tau),
            transforms = (lambda = TransformVariables.as(Real, 0.5, 1.0), tau = exp),
        ),
    ]
end
