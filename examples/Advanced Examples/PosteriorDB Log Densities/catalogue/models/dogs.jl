# Native model definitions and their explicit parameter/transform specifications.
# PosteriorDB: dogs.stan.
@model function dogs(y, shocks, avoids, N)
    local beta
    for j in 1:3
        beta[j] ~ Normal(mean = 0.0, var = 10000.0)
    end
    for i in 1:N
        eta[i] := beta[1] + beta[2] * avoids[i] + beta[3] * shocks[i]
        y[i] ~ BernoulliLogit(eta[i])
    end
end
function port_spellings(::Val{:Dogs}, args)
    y = Int.(arg(args, "y"))
    shocks, avoids = Float64.(arg(args, "shocks")), Float64.(arg(args, "avoids"))
    return [
        "" => (;
            generator = dogs(; shocks, avoids, N = length(y)),
            data = (; y), parameters = (:beta,), transforms = (;),
        ),
    ]
end

# PosteriorDB: dogs_log.stan. Its beta declarations are unconstrained;
# the Uniform factors restrict support without a coordinate transformation.
@model function dogs_log(y, shocks, avoids, N)
    local beta
    beta[1] ~ Uniform(-100.0, 0.0)
    beta[2] ~ Uniform(0.0, 100.0)
    for i in 1:N
        eta[i] := beta[1] * avoids[i] + beta[2] * shocks[i]
        y[i] ~ BernoulliLogit(eta[i])
    end
end
function port_spellings(::Val{:DogsLog}, args)
    y = Int.(arg(args, "y"))
    shocks, avoids = Float64.(arg(args, "shocks")), Float64.(arg(args, "avoids"))
    return [
        "" => (;
            generator = dogs_log(; shocks, avoids, N = length(y)),
            data = (; y), parameters = (:beta,), transforms = (;),
        ),
    ]
end

@model function dogs_hierarchical(y, shocks, avoids, N)
    a ~ Uniform(0.0, 1.0)
    b ~ Uniform(0.0, 1.0)
    for i in 1:N
        probability[i] := a^shocks[i] * b^avoids[i]
        y[i] ~ Bernoulli(probability[i])
    end
end
function port_spellings(::Val{:DogsHierarchical}, args)
    y = Int.(arg(args, "y"))
    shocks, avoids = Float64.(arg(args, "shocks")), Float64.(arg(args, "avoids"))
    return [
        "" => (;
            generator = dogs_hierarchical(; shocks, avoids, N = length(y)), data = (; y),
            parameters = (:a, :b), transforms = (
                a = TransformVariables.as(Real, 0.0, 1.0),
                b = TransformVariables.as(Real, 0.0, 1.0),
            ),
        ),
    ]
end
