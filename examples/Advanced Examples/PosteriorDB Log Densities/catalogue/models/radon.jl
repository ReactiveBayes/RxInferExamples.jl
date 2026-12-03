# Native model definitions and their explicit parameter/transform specifications.
# Included inside PosteriorDBModels. Centering is a model-construction choice;
# every probability term still comes from a native RxInfer factor.

@model function radon_county_intercept(log_radon, floor_measure, county_idx, J, N)
    local alpha
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    beta ~ Normal(mean = 0.0, var = 100.0)
    for j in 1:J
        alpha[j] ~ Normal(mean = 0.0, var = 100.0)
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end

@model function radon_hierarchical_intercept(log_radon, floor_measure, log_uppm, county_idx, J, N, noncentered)
    local alpha, beta
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for k in 1:2
        beta[k] ~ Normal(mean = 0.0, var = 100.0)
    end
    for j in 1:J
        if noncentered
            alpha_raw[j] ~ Normal(mean = 0.0, var = 1.0)
            alpha[j] := mu_alpha + sigma_alpha * alpha_raw[j]
        else
            alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
        end
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta[1] * log_uppm[i] + beta[2] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end

@model function radon_variable_intercept(log_radon, floor_measure, county_idx, J, N, noncentered)
    local alpha
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        if noncentered
            alpha_raw[j] ~ Normal(mean = 0.0, var = 1.0)
            alpha[j] := mu_alpha + sigma_alpha * alpha_raw[j]
        else
            alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
        end
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end

@model function radon_variable_slope(log_radon, floor_measure, county_idx, J, N, noncentered)
    local beta
    alpha ~ Normal(mean = 0.0, var = 100.0)
    mu_beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_beta ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        if noncentered
            beta_raw[j] ~ Normal(mean = 0.0, var = 1.0)
            beta[j] := mu_beta + sigma_beta * beta_raw[j]
        else
            beta[j] ~ Normal(mean = mu_beta, var = sigma_beta^2)
        end
    end
    for i in 1:N
        mu[i] := alpha + beta[county_idx[i]] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end

@model function radon_variable_intercept_slope(log_radon, floor_measure, county_idx, J, N, noncentered)
    local alpha, beta
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    mu_beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_beta ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        if noncentered
            alpha_raw[j] ~ Normal(mean = 0.0, var = 1.0)
            beta_raw[j] ~ Normal(mean = 0.0, var = 1.0)
            alpha[j] := mu_alpha + sigma_alpha * alpha_raw[j]
            beta[j] := mu_beta + sigma_beta * beta_raw[j]
        else
            alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
            beta[j] ~ Normal(mean = mu_beta, var = sigma_beta^2)
        end
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta[county_idx[i]] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end

function radon_data(args)
    log_radon = Float64.(arg(args, "log_radon"))
    return (;
        log_radon, floor_measure = Float64.(arg(args, "floor_measure")),
        county_idx = Int.(arg(args, "county_idx")), J = Int(arg(args, "J")), N = length(log_radon),
    )
end
function county_intercept_spec(args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_county_intercept(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha, :beta, :sigma_y), transforms = (sigma_y = exp,),
        ),
    ]
end
function hierarchical_intercept_spec(args, noncentered)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_hierarchical_intercept(;
                d.floor_measure, d.county_idx, d.J, d.N,
                log_uppm = Float64.(arg(args, "log_uppm")), noncentered
            ), data = (; d.log_radon),
            parameters = (noncentered ? :alpha_raw : :alpha, :beta, :mu_alpha, :sigma_alpha, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_y = exp),
        ),
    ]
end
function variable_intercept_spec(args, noncentered)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_intercept(; d.floor_measure, d.county_idx, d.J, d.N, noncentered),
            data = (; d.log_radon), parameters = (noncentered ? :alpha_raw : :alpha, :beta, :mu_alpha, :sigma_alpha, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_y = exp),
        ),
    ]
end
function variable_slope_spec(args, noncentered)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_slope(; d.floor_measure, d.county_idx, d.J, d.N, noncentered),
            data = (; d.log_radon), parameters = (:alpha, noncentered ? :beta_raw : :beta, :mu_beta, :sigma_beta, :sigma_y),
            transforms = (sigma_beta = exp, sigma_y = exp),
        ),
    ]
end
function variable_intercept_slope_spec(args, noncentered)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_intercept_slope(; d.floor_measure, d.county_idx, d.J, d.N, noncentered),
            data = (; d.log_radon), parameters = (
                noncentered ? :alpha_raw : :alpha, noncentered ? :beta_raw : :beta,
                :mu_alpha, :mu_beta, :sigma_alpha, :sigma_beta, :sigma_y,
            ),
            transforms = (sigma_alpha = exp, sigma_beta = exp, sigma_y = exp),
        ),
    ]
end

port_spellings(::Val{:RadonPooledAll}, args) = port_spellings(Val(:RadonPooledMN), args)
port_spellings(::Val{:RadonPartiallyPooledCAll}, args) = partial_spec(radon_partially_pooled_centered, :alpha, args)
port_spellings(::Val{:RadonPartiallyPooledNCAll}, args) = partial_spec(radon_partially_pooled_noncentered, :alpha_raw, args)
port_spellings(::Val{:RadonCountyInterceptMN}, args) = county_intercept_spec(args)
port_spellings(::Val{:RadonCountyInterceptAll}, args) = county_intercept_spec(args)
port_spellings(::Val{:RadonHierarchicalInterceptCMN}, args) = hierarchical_intercept_spec(args, false)
port_spellings(::Val{:RadonHierarchicalInterceptCAll}, args) = hierarchical_intercept_spec(args, false)
port_spellings(::Val{:RadonHierarchicalInterceptNCMN}, args) = hierarchical_intercept_spec(args, true)
port_spellings(::Val{:RadonHierarchicalInterceptNCAll}, args) = hierarchical_intercept_spec(args, true)
port_spellings(::Val{:RadonVariableInterceptCMN}, args) = variable_intercept_spec(args, false)
port_spellings(::Val{:RadonVariableInterceptCAll}, args) = variable_intercept_spec(args, false)
port_spellings(::Val{:RadonVariableInterceptNCMN}, args) = variable_intercept_spec(args, true)
port_spellings(::Val{:RadonVariableInterceptNCAll}, args) = variable_intercept_spec(args, true)
port_spellings(::Val{:RadonVariableSlopeCMN}, args) = variable_slope_spec(args, false)
port_spellings(::Val{:RadonVariableSlopeCAll}, args) = variable_slope_spec(args, false)
port_spellings(::Val{:RadonVariableSlopeNCMN}, args) = variable_slope_spec(args, true)
port_spellings(::Val{:RadonVariableSlopeNCAll}, args) = variable_slope_spec(args, true)
port_spellings(::Val{:RadonVariableInterceptSlopeCMN}, args) = variable_intercept_slope_spec(args, false)
port_spellings(::Val{:RadonVariableInterceptSlopeCAll}, args) = variable_intercept_slope_spec(args, false)
port_spellings(::Val{:RadonVariableInterceptSlopeNCMN}, args) = variable_intercept_slope_spec(args, true)
port_spellings(::Val{:RadonVariableInterceptSlopeNCAll}, args) = variable_intercept_slope_spec(args, true)
