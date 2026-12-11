# Native model definitions and their explicit parameter/transform specifications.
@model function acceleration_splines(y, Xs, Zs, Xs_sigma, Zs_sigma, N, K, J, Ks, Js)
    local bs, bs_sigma
    intercept_prior = -13.0 + 36.0 * TDist(3.0)
    scale_intercept_prior = 10.0 * TDist(3.0)
    spline_scale_prior = truncated(36.0 * TDist(3.0), 0.0, Inf)
    Intercept ~ intercept_prior
    Intercept_sigma ~ scale_intercept_prior
    sds ~ spline_scale_prior
    sds_sigma ~ spline_scale_prior
    for k in 1:K
        bs[k] ~ Uninformative()
    end
    for k in 1:Ks
        bs_sigma[k] ~ Uninformative()
    end
    zs ~ MvNormalMeanScalePrecision(zeros(J), 1.0)
    zs_sigma ~ MvNormalMeanScalePrecision(zeros(Js), 1.0)
    spline := sds * zs
    spline_sigma := sds_sigma * zs_sigma
    coefficients := vcat(bs)
    scale_coefficients := vcat(bs_sigma)
    mu := Intercept * ones(N) + Xs * coefficients + Zs * spline
    log_sigma := Intercept_sigma * ones(N) + Xs_sigma * scale_coefficients + Zs_sigma * spline_sigma
    for i in 1:N
        y[i] ~ Normal(mean = getindex(mu, i), var = exp(2 * getindex(log_sigma, i)))
    end
end
function port_spellings(::Val{:AccelSplines}, args)
    y = Float64.(arg(args, "y"))
    Xs, Zs = Float64.(arg(args, "Xs")), Float64.(arg(args, "Zs"))
    Xs_sigma, Zs_sigma = Float64.(arg(args, "Xs_sigma")), Float64.(arg(args, "Zs_sigma"))
    iszero(arg(args, "prior_only")) || throw(ArgumentError("AccelSplines supports the frozen posterior with prior_only = 0"))
    config = (;
        Xs, Zs, Xs_sigma, Zs_sigma, N = length(y), K = size(Xs, 2), J = size(Zs, 2),
        Ks = size(Xs_sigma, 2), Js = size(Zs_sigma, 2),
    )
    generator = acceleration_splines(; config...)
    return [
        "" => (;
            generator, data = (; y),
            parameters = (:Intercept, :bs, :zs, :sds, :Intercept_sigma, :bs_sigma, :zs_sigma, :sds_sigma),
            transforms = (sds = exp, sds_sigma = exp),
        ),
    ]
end

# PosteriorDB functions are kept as written, including their time-zero behavior.
growth_factor_weibull(t, omega, theta) = 1 - exp(-(t / theta)^omega)

@model function loss_curve(loss, cohort_id, t_idx, t_value, premium, C, T, N)
    local LR, growth, cohort_mean, mu, sigma
    omega ~ LogNormal(0.0, 0.5)
    theta ~ LogNormal(0.0, 0.5)
    mu_LR ~ Normal(mean = 0.0, var = 0.25)
    sd_LR ~ LogNormal(0.0, 0.5)
    loss_sd ~ LogNormal(0.0, 0.7)
    for c in 1:C
        LR[c] ~ LogNormal(mu_LR, sd_LR)
        cohort_mean[c] := LR[c] * premium[c]
    end
    for t in 1:T
        growth[t] := growth_factor_weibull(t_value[t], omega, theta)
    end
    for i in 1:N
        sigma[i] := loss_sd * premium[cohort_id[i]]
        mu[i] := cohort_mean[cohort_id[i]] * growth[t_idx[i]]
        loss[i] ~ Normal(mean = mu[i], var = sigma[i]^2)
    end
end
function port_spellings(::Val{:LossCurveSislob}, args)
    loss = Float64.(arg(args, "loss"))
    cohort_id, t_idx = Int.(arg(args, "cohort_id")), Int.(arg(args, "t_idx"))
    t_value, premium = Float64.(arg(args, "t_value")), Float64.(arg(args, "premium"))
    arg(args, "growthmodel_id") == 1 || throw(ArgumentError("LossCurveSislob supports the frozen Weibull posterior with growthmodel_id = 1"))
    C = Int(arg(args, "n_cohort"))
    return [
        "" => (;
            generator = loss_curve(; cohort_id, t_idx, t_value, premium, C, T = length(t_value), N = length(loss)),
            data = (; loss), parameters = (:omega, :theta, :LR, :mu_LR, :sd_LR, :loss_sd),
            transforms = (omega = exp, theta = exp, LR = exp, sd_LR = exp, loss_sd = exp),
        ),
    ]
end
