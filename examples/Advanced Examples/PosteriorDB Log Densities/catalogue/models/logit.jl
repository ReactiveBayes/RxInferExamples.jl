# Native model definitions and their explicit parameter/transform specifications.
@model function item_response_2pl(y, I, J)
    local theta, a, b
    sigma_theta ~ Cauchy(0.0, 2.0)
    sigma_a ~ Cauchy(0.0, 2.0)
    mu_b ~ Normal(mean = 0.0, var = 25.0)
    sigma_b ~ Cauchy(0.0, 2.0)
    for j in 1:J
        theta[j] ~ Normal(mean = 0.0, var = sigma_theta^2)
    end
    for i in 1:I
        a[i] ~ LogNormal(0.0, sigma_a)
        b[i] ~ Normal(mean = mu_b, var = sigma_b^2)
        for j in 1:J
            eta[i, j] := a[i] * (theta[j] - b[i])
            y[i, j] ~ BernoulliLogit(eta[i, j])
        end
    end
end
function port_spellings(::Val{:IRT2PL}, args)
    I, J = Int(arg(args, "I")), Int(arg(args, "J"))
    y = reshape(Int.(vec(arg(args, "y"))), I, J)
    return [
        "" => (;
            generator = item_response_2pl(; I, J), data = (; y),
            parameters = (:sigma_theta, :theta, :sigma_a, :a, :mu_b, :sigma_b, :b),
            transforms = (sigma_theta = exp, sigma_a = exp, a = exp, sigma_b = exp),
        ),
    ]
end

@model function lsat_response(r, T, N)
    local alpha, theta
    beta ~ Normal(mean = 0.0, var = 10000.0)
    for k in 1:T
        alpha[k] ~ Normal(mean = 0.0, var = 10000.0)
    end
    for j in 1:N
        theta[j] ~ Normal(mean = 0.0, var = 1.0)
        for k in 1:T
            eta[k, j] := beta * theta[j] - alpha[k]
            r[k, j] ~ BernoulliLogit(eta[k, j])
        end
    end
end
function port_spellings(::Val{:LSAT}, args)
    T, N = Int(arg(args, "T")), Int(arg(args, "N"))
    r = reshape(Int.(vec(arg(args, "r"))), T, N)
    return [
        "" => (;
            generator = lsat_response(; T, N), data = (; r),
            parameters = (:alpha, :theta, :beta), transforms = (beta = exp,),
        ),
    ]
end

@model function nes_binary_vote(vote, income, N)
    alpha ~ Uninformative()
    beta[1] ~ Uninformative()
    for i in 1:N
        eta[i] := alpha + beta[1] * income[i]
        vote[i] ~ BernoulliLogit(eta[i])
    end
end
function port_spellings(::Val{:NESLogit}, args)
    income, vote = Float64.(arg(args, "income")), Int.(arg(args, "vote"))
    return [
        "" => (;
            generator = nes_binary_vote(; income, N = length(vote)), data = (; vote),
            parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

@model function election_logit(
        y, age, edu, age_edu, state, region, black, female, black_female,
        v_prev_full, N, n_age, n_edu, n_age_edu, n_state, n_region
    )
    local a, b, c, d, e, beta
    sigma_a ~ Uninformative()
    sigma_b ~ Uninformative()
    sigma_c ~ Uninformative()
    sigma_d ~ Uninformative()
    sigma_e ~ Uninformative()
    for k in 1:5
        beta[k] ~ Normal(mean = 0.0, var = 10000.0)
    end
    for k in 1:n_age
        a[k] ~ Normal(mean = 0.0, var = sigma_a^2)
    end
    for k in 1:n_edu
        b[k] ~ Normal(mean = 0.0, var = sigma_b^2)
    end
    for k in 1:n_age_edu
        c[k] ~ Normal(mean = 0.0, var = sigma_c^2)
    end
    for k in 1:n_state
        d[k] ~ Normal(mean = 0.0, var = sigma_d^2)
    end
    for k in 1:n_region
        e[k] ~ Normal(mean = 0.0, var = sigma_e^2)
    end
    for i in 1:N
        eta[i] := beta[1] + beta[2] * black[i] + beta[3] * female[i] +
            beta[5] * black_female[i] + beta[4] * v_prev_full[i] +
            a[age[i]] + b[edu[i]] + c[age_edu[i]] + d[state[i]] + e[region[i]]
        y[i] ~ BernoulliLogit(eta[i])
    end
end
function port_spellings(::Val{:Election88}, args)
    y = Int.(arg(args, "y"))
    fields = (;
        (
            Symbol(k) => arg(args, k) for k in (
                    "age", "edu", "age_edu", "state", "region",
                    "black", "female", "v_prev_full", "n_age", "n_edu", "n_age_edu", "n_state", "n_region",
                )
        )...,
    )
    transforms = (;
        (
            s => TransformVariables.as(Real, 0.0, 100.0) for s in
                (:sigma_a, :sigma_b, :sigma_c, :sigma_d, :sigma_e)
        )...,
    )
    black_female = Float64.(fields.black) .* Float64.(fields.female)
    return [
        "" => (;
            generator = election_logit(; fields..., black_female, N = length(y)), data = (; y),
            parameters = (:a, :b, :c, :d, :e, :beta, :sigma_a, :sigma_b, :sigma_c, :sigma_d, :sigma_e), transforms,
        ),
    ]
end
