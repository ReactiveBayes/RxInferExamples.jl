# Native model definitions and their explicit parameter/transform specifications.
# Scalar graph reductions keep every regression term inside the RxInfer model.
@model function gaussian_regression(y, X, N, K, intercept, cauchy_scale)
    local beta, partial
    for k in 1:K
        beta[k] ~ Normal(mean = 0.0, var = 100.0)
    end
    if intercept
        alpha ~ Normal(mean = 0.0, var = 100.0)
    end
    if cauchy_scale
        sigma ~ Cauchy(0.0, 2.5)
    else
        sigma ~ Normal(mean = 0.0, var = 100.0)
    end
    for i in 1:N
        partial[i, 1] := X[i, 1] * beta[1]
        for k in 2:K
            partial[i, k] := partial[i, k - 1] + X[i, k] * beta[k]
        end
        if intercept
            mu[i] := alpha + partial[i, K]
            y[i] ~ Normal(mean = mu[i], var = sigma^2)
        else
            y[i] ~ Normal(mean = partial[i, K], var = sigma^2)
        end
    end
end

function gaussian_regression_spec(args, xname, intercept, cauchy_scale)
    y = Float64.(arg(args, "y"))
    X = Float64.(arg(args, xname))
    return [
        "" => (;
            generator = gaussian_regression(; X, N = length(y), K = size(X, 2), intercept, cauchy_scale),
            data = (; y), parameters = intercept ? (:alpha, :beta, :sigma) : (:beta, :sigma),
            transforms = (sigma = exp,),
        ),
    ]
end
port_spellings(::Val{:ArK}, args) = gaussian_regression_spec(args, "lags", true, true)
port_spellings(::Val{:SblriBLR}, args) = gaussian_regression_spec(args, "X", false, false)

@model function arma11(y, yobs, N)
    local prediction, residual
    mu ~ Normal(mean = 0.0, var = 100.0)
    phi ~ Normal(mean = 0.0, var = 4.0)
    theta ~ Normal(mean = 0.0, var = 4.0)
    sigma ~ Cauchy(0.0, 2.5)
    prediction[1] := mu + phi * mu
    residual[1] := yobs[1] - prediction[1]
    y[1] ~ Normal(mean = prediction[1], var = sigma^2)
    for i in 2:N
        prediction[i] := mu + phi * yobs[i - 1] + theta * residual[i - 1]
        residual[i] := yobs[i] - prediction[i]
        y[i] ~ Normal(mean = prediction[i], var = sigma^2)
    end
end
function port_spellings(::Val{:ARMA11}, args)
    y = Float64.(arg(args, "y"))
    return [
        "" => (;
            generator = arma11(; yobs = y, N = length(y)), data = (; y),
            parameters = (:mu, :phi, :theta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end
