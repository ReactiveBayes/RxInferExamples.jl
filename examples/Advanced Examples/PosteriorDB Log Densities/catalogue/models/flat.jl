# Native model definitions and their explicit parameter/transform specifications.
# Native flat factors represent Stan parameters with no prior statement.
# Positive scales retain their exp transformation and its Jacobian.
@model function flat_gaussian_regression(y, X, N, K, cauchy_scale)
    local beta, partial
    for k in 1:K
        beta[k] ~ Uninformative()
    end
    if cauchy_scale
        sigma ~ Cauchy(0.0, 2.5)
    else
        sigma ~ Uninformative()
    end
    for i in 1:N
        partial[i, 1] := X[i, 1] * beta[1]
        for k in 2:K
            partial[i, k] := partial[i, k - 1] + X[i, k] * beta[k]
        end
        y[i] ~ Normal(mean = partial[i, K], var = sigma^2)
    end
end

function flat_gaussian_spec(args, response = "y"; cauchy_scale = false)
    y = Float64.(arg(args, response))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = flat_gaussian_regression(; X, N = length(y), K = size(X, 2), cauchy_scale),
            data = (; y), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

port_spellings(::Val{:EarnHeight}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:Log10EarnHeight}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogEarnHeight}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogEarnHeightMale}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogEarnInteraction}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogEarnInteractionZ}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogEarnLogheightMale}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:Mesquite}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogMesquite}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogMesquiteLogVA}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogMesquiteLogVAS}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogMesquiteLogVASH}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:LogMesquiteLogVolume}, args) = flat_gaussian_spec(args)
port_spellings(::Val{:NES1972}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:NES1976}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:NES1980}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:NES1984}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:NES1988}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:NES1992}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:NES1996}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:NES2000}, args) = flat_gaussian_spec(args, "partyid7")
port_spellings(::Val{:KidscoreInteractionC}, args) = flat_gaussian_spec(args, "kid_score")
port_spellings(::Val{:KidscoreInteractionC2}, args) = flat_gaussian_spec(args, "kid_score")
port_spellings(::Val{:KidscoreInteractionZ}, args) = flat_gaussian_spec(args, "kid_score")
port_spellings(::Val{:KidscoreMomWork}, args) = flat_gaussian_spec(args, "kid_score")
port_spellings(::Val{:KidscoreInteraction}, args) = flat_gaussian_spec(args, "kid_score"; cauchy_scale = true)
port_spellings(::Val{:KidscoreMomhs}, args) = flat_gaussian_spec(args, "kid_score"; cauchy_scale = true)
port_spellings(::Val{:KidscoreMomiq}, args) = flat_gaussian_spec(args, "kid_score"; cauchy_scale = true)
port_spellings(::Val{:KidscoreMomhsiq}, args) = flat_gaussian_spec(args, "kid_score"; cauchy_scale = true)

@model function wells_regression(switched, X, N, K, intercept)
    local beta, partial
    for k in 1:K
        beta[k] ~ Uninformative()
    end
    if intercept
        alpha ~ Uninformative()
    end
    for i in 1:N
        partial[i, 1] := X[i, 1] * beta[1]
        for k in 2:K
            partial[i, k] := partial[i, k - 1] + X[i, k] * beta[k]
        end
        if intercept
            eta[i] := alpha + partial[i, K]
            switched[i] ~ BernoulliLogit(eta[i])
        else
            switched[i] ~ BernoulliLogit(partial[i, K])
        end
    end
end
function wells_spec(args; intercept = true)
    switched = Int.(arg(args, "switched"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_regression(; X, N = length(switched), K = size(X, 2), intercept),
            data = (; switched), parameters = intercept ? (:alpha, :beta) : (:beta,), transforms = (;),
        ),
    ]
end
port_spellings(::Val{:WellsDist}, args) = wells_spec(args; intercept = false)
port_spellings(::Val{:WellsDist100}, args) = wells_spec(args)
port_spellings(::Val{:WellsDist100Ars}, args) = wells_spec(args)
port_spellings(::Val{:WellsDAE}, args) = wells_spec(args)
port_spellings(::Val{:WellsDAEC}, args) = wells_spec(args)
port_spellings(::Val{:WellsDAAEC}, args) = wells_spec(args)
port_spellings(::Val{:WellsDAEInter}, args) = wells_spec(args)
port_spellings(::Val{:WellsInteraction}, args) = wells_spec(args)
port_spellings(::Val{:WellsInteractionC}, args) = wells_spec(args)

@model function kilpisjarvi(y, x, N, pmualpha, psalpha, pmubeta, psbeta)
    alpha ~ Normal(mean = pmualpha, var = psalpha^2)
    beta ~ Normal(mean = pmubeta, var = psbeta^2)
    sigma ~ Uninformative()
    for i in 1:N
        mu[i] := alpha + beta * x[i]
        y[i] ~ Normal(mean = mu[i], var = sigma^2)
    end
end
function port_spellings(::Val{:Kilpisjarvi}, args)
    y, x = Float64.(arg(args, "y")), Float64.(arg(args, "x"))
    priors = (; (Symbol(k) => Float64(arg(args, k)) for k in ("pmualpha", "psalpha", "pmubeta", "psbeta"))...)
    return [
        "" => (;
            generator = kilpisjarvi(; x, N = length(y), priors...), data = (; y),
            parameters = (:alpha, :beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

@model function rats(y, rat, x, xbar, N, J)
    local alpha, beta
    mu_alpha ~ Normal(mean = 0.0, var = 10000.0)
    mu_beta ~ Normal(mean = 0.0, var = 10000.0)
    sigma_y ~ Uninformative()
    sigma_alpha ~ Uninformative()
    sigma_beta ~ Uninformative()
    for j in 1:J
        alpha[j] ~ Normal(mean = mu_alpha, var = sigma_alpha^2)
        beta[j] ~ Normal(mean = mu_beta, var = sigma_beta^2)
    end
    for i in 1:N
        mu[i] := alpha[rat[i]] + beta[rat[i]] * (x[i] - xbar)
        y[i] ~ Normal(mean = mu[i], var = sigma_y^2)
    end
end
function port_spellings(::Val{:Rats}, args)
    y = Float64.(arg(args, "y"))
    return [
        "" => (;
            generator = rats(;
                rat = Int.(arg(args, "rat")), x = Float64.(arg(args, "x")),
                xbar = Float64(arg(args, "xbar")), N = length(y), J = Int(arg(args, "N"))
            ), data = (; y),
            parameters = (:alpha, :beta, :mu_alpha, :mu_beta, :sigma_alpha, :sigma_beta, :sigma_y),
            transforms = (sigma_alpha = exp, sigma_beta = exp, sigma_y = exp),
        ),
    ]
end
