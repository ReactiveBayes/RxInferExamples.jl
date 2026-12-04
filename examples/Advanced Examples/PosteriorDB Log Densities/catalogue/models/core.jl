# Native model definitions and their explicit parameter/transform specifications.
# Stan's positive parameter declarations are supplied as exp transformations
# to logdensity_model. Untruncated Normal/Cauchy factors retain Stan's target
# constants; Wren's normalized half priors differ by a constant only.
@model function eight_schools_centered(y, sigma, J)
    mu ~ Normal(mean = 0.0, var = 25.0)
    tau ~ Cauchy(0.0, 5.0)
    for j in 1:J
        theta[j] ~ Normal(mean = mu, var = tau^2)
        y[j] ~ Normal(mean = theta[j], var = sigma[j]^2)
    end
end

@model function eight_schools_noncentered(y, sigma, J)
    mu ~ Normal(mean = 0.0, var = 25.0)
    tau ~ Cauchy(0.0, 5.0)
    for j in 1:J
        theta_trans[j] ~ Normal(mean = 0.0, var = 1.0)
        theta[j] := mu + tau * theta_trans[j]
        y[j] ~ Normal(mean = theta[j], var = sigma[j]^2)
    end
end

function schools_spec(model, parameter, args)
    y, sigma = Float64.(arg(args, "y")), Float64.(arg(args, "sigma"))
    return [
        "" => (;
            generator = model(; sigma, J = length(y)), data = (; y),
            parameters = (parameter, :mu, :tau), transforms = (tau = exp,),
        ),
    ]
end
port_spellings(::Val{:EightSchoolsCentered}, args) = schools_spec(eight_schools_centered, :theta, args)
port_spellings(::Val{:EightSchoolsNoncentered}, args) = schools_spec(eight_schools_noncentered, :theta_trans, args)

@model function radon_pooled(log_radon, floor_measure, N)
    alpha ~ Normal(mean = 0.0, var = 100.0)
    beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for i in 1:N
        mu[i] := alpha + beta * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end
function port_spellings(::Val{:RadonPooledMN}, args)
    log_radon = Float64.(arg(args, "log_radon"))
    return [
        "" => (;
            generator = radon_pooled(; floor_measure = Float64.(arg(args, "floor_measure")), N = length(log_radon)),
            data = (; log_radon), parameters = (:alpha, :beta, :sigma_y), transforms = (sigma_y = exp,),
        ),
    ]
end

@model function radon_partially_pooled_centered(log_radon, county_idx, J, N)
    local alpha
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
    end
    for i in 1:N
        log_radon[i] ~ Normal(mean = alpha[county_idx[i]], var = sigma_y^2)
    end
end

@model function radon_partially_pooled_noncentered(log_radon, county_idx, J, N)
    local alpha
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        alpha_raw[j] ~ Normal(mean = 0.0, var = 1.0)
        alpha[j] := mu_alpha + sigma_alpha * alpha_raw[j]
    end
    for i in 1:N
        log_radon[i] ~ Normal(mean = alpha[county_idx[i]], var = sigma_y^2)
    end
end
function partial_spec(model, parameter, args)
    log_radon = Float64.(arg(args, "log_radon"))
    return [
        "" => (;
            generator = model(; county_idx = Int.(arg(args, "county_idx")), J = Int(arg(args, "J")), N = length(log_radon)),
            data = (; log_radon), parameters = (parameter, :mu_alpha, :sigma_alpha, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonPartiallyPooledCMN}, args) = partial_spec(radon_partially_pooled_centered, :alpha, args)
port_spellings(::Val{:RadonPartiallyPooledNCMN}, args) = partial_spec(radon_partially_pooled_noncentered, :alpha_raw, args)
