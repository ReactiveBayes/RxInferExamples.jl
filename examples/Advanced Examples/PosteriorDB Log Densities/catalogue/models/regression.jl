# Native model definitions and their explicit parameter/transform specifications.
# PosteriorDB: blr.stan (sblri and sblrc share this program).
@model function blr(y, X, N, D)
    beta ~ MvNormalMeanScalePrecision(zeros(D), 0.01)
    sigma ~ Normal(mean = 0.0, var = 100.0)
    y ~ MvNormalMeanScalePrecision(X * beta, 1 / sigma^2)
end
function port_spellings(::Val{:SblriBLR}, args)
    y, X = Float64.(arg(args, "y")), Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = blr(; X, N = length(y), D = size(X, 2)),
            data = (; y), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end
port_spellings(::Val{:SblrcBLR}, args) = port_spellings(Val(:SblriBLR), args)

# PosteriorDB: arK.stan. Its first K observations initialize the lag history.
@model function arK(y, yobs, K, T)
    alpha ~ Normal(mean = 0.0, var = 100.0)
    beta ~ MvNormalMeanScalePrecision(zeros(K), 0.01)
    sigma ~ Cauchy(0.0, 2.5)
    for t in (K + 1):T
        mu[t] := alpha + dot(beta, yobs[(t - 1):-1:(t - K)])
        y[t] ~ Normal(mean = mu[t], var = sigma^2)
    end
end
function port_spellings(::Val{:ArK}, args)
    lags = Float64.(arg(args, "lags"))
    y = vcat(reverse(lags[1, :]), Float64.(arg(args, "y")))
    return [
        "" => (;
            generator = arK(; yobs = y, K = size(lags, 2), T = length(y)),
            data = (; y), parameters = (:alpha, :beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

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
