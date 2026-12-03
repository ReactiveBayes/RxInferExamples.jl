# Native model definitions and their explicit parameter/transform specifications.
# The pinned rstan_downloads-prophet entry uses
# the linear trend. D, Xa and Xm below are transformations of observed data.
@model function prophet_linear(y, t, D, Xa, Xm, sigmas, tau, N, K, S)
    local delta, beta, cp_sum, add_sum, mult_sum, trend, mu
    k ~ Normal(mean = 0.0, var = 25.0)
    m ~ Normal(mean = 0.0, var = 25.0)
    sigma_obs ~ Normal(mean = 0.0, var = 0.25)
    for s in 1:S
        delta[s] ~ Laplace(0.0, tau)
    end
    for j in 1:K
        beta[j] ~ Normal(mean = 0.0, var = sigmas[j]^2)
    end
    for i in 1:N
        if S > 0
            cp_sum[i, 1] := D[i, 1] * delta[1]
            for s in 2:S
                cp_sum[i, s] := cp_sum[i, s - 1] + D[i, s] * delta[s]
            end
            trend[i] := k * t[i] + m + cp_sum[i, S]
        else
            trend[i] := k * t[i] + m
        end
        add_sum[i, 1] := Xa[i, 1] * beta[1]
        mult_sum[i, 1] := Xm[i, 1] * beta[1]
        for j in 2:K
            add_sum[i, j] := add_sum[i, j - 1] + Xa[i, j] * beta[j]
            mult_sum[i, j] := mult_sum[i, j - 1] + Xm[i, j] * beta[j]
        end
        mu[i] := trend[i] * (1.0 + mult_sum[i, K]) + add_sum[i, K]
        y[i] ~ Normal(mean = mu[i], var = sigma_obs^2)
    end
end

function port_spellings(::Val{:Prophet}, args)
    y, t, t_change = Float64.(arg(args, "y")), Float64.(arg(args, "t")), Float64.(arg(args, "t_change"))
    A, X = Float64.(arg(args, "A")), Float64.(arg(args, "X"))
    sigmas, tau = Float64.(arg(args, "sigmas")), Float64(arg(args, "tau"))
    s_a, s_m = Float64.(arg(args, "s_a")), Float64.(arg(args, "s_m"))
    S, K = length(t_change), length(sigmas)
    D = A .* (t .- transpose(t_change))
    Xa, Xm = X .* transpose(s_a), X .* transpose(s_m)
    parameters = S == 0 ? (:k, :m, :sigma_obs, :beta) : (:k, :m, :delta, :sigma_obs, :beta)
    return [
        "" => (;
            generator = prophet_linear(; t, D, Xa, Xm, sigmas, tau, N = length(y), K, S),
            data = (; y), parameters, transforms = (sigma_obs = exp,),
        ),
    ]
end
