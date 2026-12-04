# Native model definitions and their explicit parameter/transform specifications.
# The pinned rstan_downloads-prophet entry and Wren's matching model use
# the linear trend. A, Xa and Xm below are transformations of observed data.
# The original Stan program also defines its linear trend as a function.
prophet_linear_trend(k, m, delta, t, A, t_change) =
    (k .+ A * delta) .* t .+ (m .- A * (t_change .* delta))

@model function prophet_linear(y, t, A, t_change, Xa, Xm, sigmas, tau, N, K, S)
    local delta
    k ~ Normal(mean = 0.0, var = 25.0)
    m ~ Normal(mean = 0.0, var = 25.0)
    sigma_obs ~ Normal(mean = 0.0, var = 0.25)
    for s in 1:S
        delta[s] ~ Laplace(0.0, tau)
    end
    beta ~ MvNormal(mean = zeros(K), covariance = Diagonal(sigmas .^ 2))
    changepoints := vcat(delta)
    trend := prophet_linear_trend(k, m, changepoints, t, A, t_change)
    multiplicative := Xm * beta
    additive := Xa * beta
    for i in 1:N
        mu[i] := getindex(trend, i) * (1.0 + getindex(multiplicative, i)) + getindex(additive, i)
        y[i] ~ Normal(mean = mu[i], var = sigma_obs^2)
    end
end

function port_spellings(::Val{:Prophet}, args)
    y, t, t_change = Float64.(arg(args, "y")), Float64.(arg(args, "t")), Float64.(arg(args, "t_change"))
    A, X = Float64.(arg(args, "A")), Float64.(arg(args, "X"))
    sigmas, tau = Float64.(arg(args, "sigmas")), Float64(arg(args, "tau"))
    s_a, s_m = Float64.(arg(args, "s_a")), Float64.(arg(args, "s_m"))
    S, K = length(t_change), length(sigmas)
    Xa, Xm = X .* transpose(s_a), X .* transpose(s_m)
    S > 0 || throw(ArgumentError("Prophet supports the frozen posterior with positive changepoint count"))
    parameters = (:k, :m, :delta, :sigma_obs, :beta)
    return [
        "" => (;
            generator = prophet_linear(; t, A, t_change, Xa, Xm, sigmas, tau, N = length(y), K, S),
            data = (; y), parameters, transforms = (sigma_obs = exp,),
        ),
    ]
end
