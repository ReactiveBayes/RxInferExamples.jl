# Native model definitions and their explicit parameter/transform specifications.
# Separate centered and noncentered PosteriorDB programs; datasets share their program.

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

@model function radon_hierarchical_intercept_centered(log_radon, floor_measure, log_uppm, county_idx, J, N)
    local alpha, beta
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for k in 1:2
        beta[k] ~ Normal(mean = 0.0, var = 100.0)
    end
    for j in 1:J
        alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta[1] * log_uppm[i] + beta[2] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end


@model function radon_hierarchical_intercept_noncentered(log_radon, floor_measure, log_uppm, county_idx, J, N)
    local alpha, beta
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for k in 1:2
        beta[k] ~ Normal(mean = 0.0, var = 100.0)
    end
    for j in 1:J
        alpha_raw[j] ~ Normal(mean = 0.0, var = 1.0)
        alpha[j] := mu_alpha + sigma_alpha * alpha_raw[j]
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta[1] * log_uppm[i] + beta[2] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end


@model function radon_variable_intercept_centered(log_radon, floor_measure, county_idx, J, N)
    local alpha
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end


@model function radon_variable_intercept_noncentered(log_radon, floor_measure, county_idx, J, N)
    local alpha
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        alpha_raw[j] ~ Normal(mean = 0.0, var = 1.0)
        alpha[j] := mu_alpha + sigma_alpha * alpha_raw[j]
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end


@model function radon_variable_slope_centered(log_radon, floor_measure, county_idx, J, N)
    local beta
    alpha ~ Normal(mean = 0.0, var = 100.0)
    mu_beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_beta ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        beta[j] ~ Normal(mean = mu_beta, var = sigma_beta^2)
    end
    for i in 1:N
        mu[i] := alpha + beta[county_idx[i]] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end


@model function radon_variable_slope_noncentered(log_radon, floor_measure, county_idx, J, N)
    local beta
    alpha ~ Normal(mean = 0.0, var = 100.0)
    mu_beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_beta ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        beta_raw[j] ~ Normal(mean = 0.0, var = 1.0)
        beta[j] := mu_beta + sigma_beta * beta_raw[j]
    end
    for i in 1:N
        mu[i] := alpha + beta[county_idx[i]] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end


@model function radon_variable_intercept_slope_centered(log_radon, floor_measure, county_idx, J, N)
    local alpha, beta
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    mu_beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_beta ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
        beta[j] ~ Normal(mean = mu_beta, var = sigma_beta^2)
    end
    for i in 1:N
        mu[i] := alpha[county_idx[i]] + beta[county_idx[i]] * floor_measure[i]
        log_radon[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end


@model function radon_variable_intercept_slope_noncentered(log_radon, floor_measure, county_idx, J, N)
    local alpha, beta
    mu_alpha ~ Normal(mean = 0.0, var = 100.0)
    mu_beta ~ Normal(mean = 0.0, var = 100.0)
    sigma_alpha ~ Normal(mean = 0.0, var = 1.0)
    sigma_beta ~ Normal(mean = 0.0, var = 1.0)
    sigma_y ~ Normal(mean = 0.0, var = 1.0)
    for j in 1:J
        alpha_raw[j] ~ Normal(mean = 0.0, var = 1.0)
        beta_raw[j] ~ Normal(mean = 0.0, var = 1.0)
        alpha[j] := mu_alpha + sigma_alpha * alpha_raw[j]
        beta[j] := mu_beta + sigma_beta * beta_raw[j]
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
function port_spellings(::Val{:RadonCountyInterceptMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_county_intercept(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha, :beta, :sigma_y),
            transforms = (sigma_y = exp,),
        ),
    ]
end
port_spellings(::Val{:RadonCountyInterceptAll}, args) = port_spellings(Val(:RadonCountyInterceptMN), args)

function port_spellings(::Val{:RadonHierarchicalInterceptCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_hierarchical_intercept_centered(; d.floor_measure, d.county_idx, d.J, d.N, log_uppm = Float64.(arg(args, "log_uppm"))),
            data = (; d.log_radon), parameters = (:alpha, :beta, :mu_alpha, :sigma_alpha, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonHierarchicalInterceptCAll}, args) = port_spellings(Val(:RadonHierarchicalInterceptCMN), args)

function port_spellings(::Val{:RadonHierarchicalInterceptNCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_hierarchical_intercept_noncentered(; d.floor_measure, d.county_idx, d.J, d.N, log_uppm = Float64.(arg(args, "log_uppm"))),
            data = (; d.log_radon), parameters = (:alpha_raw, :beta, :mu_alpha, :sigma_alpha, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonHierarchicalInterceptNCAll}, args) = port_spellings(Val(:RadonHierarchicalInterceptNCMN), args)

function port_spellings(::Val{:RadonVariableInterceptCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_intercept_centered(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha, :beta, :mu_alpha, :sigma_alpha, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonVariableInterceptCAll}, args) = port_spellings(Val(:RadonVariableInterceptCMN), args)

function port_spellings(::Val{:RadonVariableInterceptNCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_intercept_noncentered(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha_raw, :beta, :mu_alpha, :sigma_alpha, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonVariableInterceptNCAll}, args) = port_spellings(Val(:RadonVariableInterceptNCMN), args)

function port_spellings(::Val{:RadonVariableSlopeCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_slope_centered(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha, :beta, :mu_beta, :sigma_beta, :sigma_y),
            transforms = (sigma_beta = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonVariableSlopeCAll}, args) = port_spellings(Val(:RadonVariableSlopeCMN), args)

function port_spellings(::Val{:RadonVariableSlopeNCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_slope_noncentered(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha, :beta_raw, :mu_beta, :sigma_beta, :sigma_y),
            transforms = (sigma_beta = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonVariableSlopeNCAll}, args) = port_spellings(Val(:RadonVariableSlopeNCMN), args)

function port_spellings(::Val{:RadonVariableInterceptSlopeCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_intercept_slope_centered(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha, :beta, :mu_alpha, :mu_beta, :sigma_alpha, :sigma_beta, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_beta = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonVariableInterceptSlopeCAll}, args) = port_spellings(Val(:RadonVariableInterceptSlopeCMN), args)

function port_spellings(::Val{:RadonVariableInterceptSlopeNCMN}, args)
    d = radon_data(args)
    return [
        "" => (;
            generator = radon_variable_intercept_slope_noncentered(; d.floor_measure, d.county_idx, d.J, d.N),
            data = (; d.log_radon), parameters = (:alpha_raw, :beta_raw, :mu_alpha, :mu_beta, :sigma_alpha, :sigma_beta, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_beta = exp, sigma_y = exp),
        ),
    ]
end
port_spellings(::Val{:RadonVariableInterceptSlopeNCAll}, args) = port_spellings(Val(:RadonVariableInterceptSlopeNCMN), args)

port_spellings(::Val{:RadonPooledAll}, args) = port_spellings(Val(:RadonPooledMN), args)
port_spellings(::Val{:RadonPartiallyPooledCAll}, args) = port_spellings(Val(:RadonPartiallyPooledCMN), args)
port_spellings(::Val{:RadonPartiallyPooledNCAll}, args) = port_spellings(Val(:RadonPartiallyPooledNCMN), args)
