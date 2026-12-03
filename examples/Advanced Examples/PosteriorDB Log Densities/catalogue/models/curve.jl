# Native model definitions and their explicit parameter/transform specifications.
@model function acceleration_splines(
        y, Xs, Zs, Xs_sigma, Zs_sigma, N, K, J, Ks, Js,
        prior_only, mean_prior, scale_prior, spline_prior
    )
    local bs, zs, bs_sigma, zs_sigma, spline, spline_sigma
    local mu_linear, mu_spline, scale_linear, scale_spline, mu, sigma
    Intercept ~ mean_prior
    Intercept_sigma ~ scale_prior
    sds ~ spline_prior
    sds_sigma ~ spline_prior
    for k in 1:K
        bs[k] ~ Uninformative()
    end
    for k in 1:Ks
        bs_sigma[k] ~ Uninformative()
    end
    for j in 1:J
        zs[j] ~ Normal(mean = 0.0, var = 1.0)
        spline[j] := sds * zs[j]
    end
    for j in 1:Js
        zs_sigma[j] ~ Normal(mean = 0.0, var = 1.0)
        spline_sigma[j] := sds_sigma * zs_sigma[j]
    end
    if !prior_only
        for i in 1:N
            mu_linear[i, 1] := Xs[i, 1] * bs[1]
            for k in 2:K
                mu_linear[i, k] := mu_linear[i, k - 1] + Xs[i, k] * bs[k]
            end
            mu_spline[i, 1] := Zs[i, 1] * spline[1]
            for j in 2:J
                mu_spline[i, j] := mu_spline[i, j - 1] + Zs[i, j] * spline[j]
            end
            scale_linear[i, 1] := Xs_sigma[i, 1] * bs_sigma[1]
            for k in 2:Ks
                scale_linear[i, k] := scale_linear[i, k - 1] + Xs_sigma[i, k] * bs_sigma[k]
            end
            scale_spline[i, 1] := Zs_sigma[i, 1] * spline_sigma[1]
            for j in 2:Js
                scale_spline[i, j] := scale_spline[i, j - 1] + Zs_sigma[i, j] * spline_sigma[j]
            end
            mu[i] := Intercept + mu_linear[i, K] + mu_spline[i, J]
            sigma[i] := exp(Intercept_sigma + scale_linear[i, Ks] + scale_spline[i, Js])
            y[i] ~ Normal(mean = mu[i], var = sigma[i]^2)
        end
    end
end
function port_spellings(::Val{:AccelSplines}, args)
    y = Float64.(arg(args, "y"))
    Xs, Zs = Float64.(arg(args, "Xs")), Float64.(arg(args, "Zs"))
    Xs_sigma, Zs_sigma = Float64.(arg(args, "Xs_sigma")), Float64.(arg(args, "Zs_sigma"))
    prior_only = !iszero(arg(args, "prior_only"))
    priors = (
        mean_prior = LocationScale(-13.0, 36.0, TDist(3.0)),
        scale_prior = LocationScale(0.0, 10.0, TDist(3.0)),
        spline_prior = truncated(LocationScale(0.0, 36.0, TDist(3.0)), 0.0, Inf),
    )
    config = (;
        Xs, Zs, Xs_sigma, Zs_sigma, N = length(y), K = size(Xs, 2), J = size(Zs, 2),
        Ks = size(Xs_sigma, 2), Js = size(Zs_sigma, 2), prior_only, priors...,
    )
    generator = prior_only ? acceleration_splines(; y = nothing, config...) : acceleration_splines(; config...)
    return [
        "" => (;
            generator, data = prior_only ? (;) : (; y),
            parameters = (:Intercept, :bs, :zs, :sds, :Intercept_sigma, :bs_sigma, :zs_sigma, :sds_sigma),
            transforms = (sds = exp, sds_sigma = exp),
        ),
    ]
end

@model function loss_curve(loss, cohort_id, t_idx, t_value, premium, growthmodel_id, C, T, N)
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
        if t_value[t] > 0
            if growthmodel_id == 1
                growth[t] := 1.0 - exp(0.0 - (t_value[t] / theta)^omega)
            else
                growth[t] := t_value[t]^omega / (t_value[t]^omega + theta^omega)
            end
        end
    end
    for i in 1:N
        sigma[i] := loss_sd * premium[cohort_id[i]]
        # Both growth curves equal zero at observed time zero; using that
        # exact limit also avoids differentiating 0^omega with respect to omega.
        if iszero(t_value[t_idx[i]])
            loss[i] ~ Normal(mean = 0.0, var = sigma[i]^2)
        else
            mu[i] := cohort_mean[cohort_id[i]] * growth[t_idx[i]]
            loss[i] ~ Normal(mean = mu[i], var = sigma[i]^2)
        end
    end
end
function port_spellings(::Val{:LossCurveSislob}, args)
    loss = Float64.(arg(args, "loss"))
    cohort_id, t_idx = Int.(arg(args, "cohort_id")), Int.(arg(args, "t_idx"))
    t_value, premium = Float64.(arg(args, "t_value")), Float64.(arg(args, "premium"))
    growthmodel_id, C = Int(arg(args, "growthmodel_id")), Int(arg(args, "n_cohort"))
    return [
        "" => (;
            generator = loss_curve(; cohort_id, t_idx, t_value, premium, growthmodel_id, C, T = length(t_value), N = length(loss)),
            data = (; loss), parameters = (:omega, :theta, :LR, :mu_LR, :sd_LR, :loss_sd),
            transforms = (omega = exp, theta = exp, LR = exp, sd_LR = exp, loss_sd = exp),
        ),
    ]
end
