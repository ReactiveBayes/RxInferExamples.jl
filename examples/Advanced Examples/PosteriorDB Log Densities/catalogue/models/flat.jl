# Native model definitions and their explicit parameter/transform specifications.
# One model body per PosteriorDB Stan program. Inputs named log_*, c_*, z_*,
# inter and age/work indicators are the corresponding Stan transformed data.
# Only the benchmark adapters unpack the frozen Wren design-matrix encoding.
# Uninformative factors allocate Stan parameters that have no prior statement.

# PosteriorDB: earn_height.stan
@model function earn_height(earn, height)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    earn .~ Normal(mean = beta[1] .+ beta[2] .* height, var = sigma^2)
end
function port_spellings(::Val{:EarnHeight}, args)
    earn = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = earn_height(; height = X[:, 2]),
            data = (; earn), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: log10earn_height.stan
@model function log10earn_height(log10_earn, height)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log10_earn .~ Normal(mean = beta[1] .+ beta[2] .* height, var = sigma^2)
end
function port_spellings(::Val{:Log10EarnHeight}, args)
    log10_earn = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = log10earn_height(; height = X[:, 2]),
            data = (; log10_earn), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logearn_height.stan
@model function logearn_height(log_earn, height)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_earn .~ Normal(mean = beta[1] .+ beta[2] .* height, var = sigma^2)
end
function port_spellings(::Val{:LogEarnHeight}, args)
    log_earn = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logearn_height(; height = X[:, 2]),
            data = (; log_earn), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logearn_height_male.stan
@model function logearn_height_male(log_earn, height, male)
    local beta
    for k in 1:3
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_earn .~ Normal(mean = beta[1] .+ beta[2] .* height .+ beta[3] .* male, var = sigma^2)
end
function port_spellings(::Val{:LogEarnHeightMale}, args)
    log_earn = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logearn_height_male(; height = X[:, 2], male = X[:, 3]),
            data = (; log_earn), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logearn_interaction.stan
@model function logearn_interaction(log_earn, height, male, inter)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_earn .~ Normal(mean = beta[1] .+ beta[2] .* height .+ beta[3] .* male .+ beta[4] .* inter, var = sigma^2)
end
function port_spellings(::Val{:LogEarnInteraction}, args)
    log_earn = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logearn_interaction(; height = X[:, 2], male = X[:, 3], inter = X[:, 4]),
            data = (; log_earn), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logearn_interaction_z.stan
@model function logearn_interaction_z(log_earn, z_height, male, inter)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_earn .~ Normal(mean = beta[1] .+ beta[2] .* z_height .+ beta[3] .* male .+ beta[4] .* inter, var = sigma^2)
end
function port_spellings(::Val{:LogEarnInteractionZ}, args)
    log_earn = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logearn_interaction_z(; z_height = X[:, 2], male = X[:, 3], inter = X[:, 4]),
            data = (; log_earn), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logearn_logheight_male.stan
@model function logearn_logheight_male(log_earn, log_height, male)
    local beta
    for k in 1:3
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_earn .~ Normal(mean = beta[1] .+ beta[2] .* log_height .+ beta[3] .* male, var = sigma^2)
end
function port_spellings(::Val{:LogEarnLogheightMale}, args)
    log_earn = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logearn_logheight_male(; log_height = X[:, 2], male = X[:, 3]),
            data = (; log_earn), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: mesquite.stan
@model function mesquite(weight, diam1, diam2, canopy_height, total_height, density, group)
    local beta
    for k in 1:7
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    weight .~ Normal(mean = beta[1] .+ beta[2] .* diam1 .+ beta[3] .* diam2 .+ beta[4] .* canopy_height .+ beta[5] .* total_height .+ beta[6] .* density .+ beta[7] .* group, var = sigma^2)
end
function port_spellings(::Val{:Mesquite}, args)
    weight = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = mesquite(; diam1 = X[:, 2], diam2 = X[:, 3], canopy_height = X[:, 4], total_height = X[:, 5], density = X[:, 6], group = X[:, 7]),
            data = (; weight), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logmesquite.stan
@model function logmesquite(log_weight, log_diam1, log_diam2, log_canopy_height, log_total_height, log_density, group)
    local beta
    for k in 1:7
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_weight .~ Normal(mean = beta[1] .+ beta[2] .* log_diam1 .+ beta[3] .* log_diam2 .+ beta[4] .* log_canopy_height .+ beta[5] .* log_total_height .+ beta[6] .* log_density .+ beta[7] .* group, var = sigma^2)
end
function port_spellings(::Val{:LogMesquite}, args)
    log_weight = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logmesquite(; log_diam1 = X[:, 2], log_diam2 = X[:, 3], log_canopy_height = X[:, 4], log_total_height = X[:, 5], log_density = X[:, 6], group = X[:, 7]),
            data = (; log_weight), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logmesquite_logva.stan
@model function logmesquite_logva(log_weight, log_canopy_volume, log_canopy_area, group)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_weight .~ Normal(mean = beta[1] .+ beta[2] .* log_canopy_volume .+ beta[3] .* log_canopy_area .+ beta[4] .* group, var = sigma^2)
end
function port_spellings(::Val{:LogMesquiteLogVA}, args)
    log_weight = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logmesquite_logva(; log_canopy_volume = X[:, 2], log_canopy_area = X[:, 3], group = X[:, 4]),
            data = (; log_weight), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logmesquite_logvas.stan
@model function logmesquite_logvas(log_weight, log_canopy_volume, log_canopy_area, log_canopy_shape, log_total_height, log_density, group)
    local beta
    for k in 1:7
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_weight .~ Normal(mean = beta[1] .+ beta[2] .* log_canopy_volume .+ beta[3] .* log_canopy_area .+ beta[4] .* log_canopy_shape .+ beta[5] .* log_total_height .+ beta[6] .* log_density .+ beta[7] .* group, var = sigma^2)
end
function port_spellings(::Val{:LogMesquiteLogVAS}, args)
    log_weight = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logmesquite_logvas(; log_canopy_volume = X[:, 2], log_canopy_area = X[:, 3], log_canopy_shape = X[:, 4], log_total_height = X[:, 5], log_density = X[:, 6], group = X[:, 7]),
            data = (; log_weight), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logmesquite_logvash.stan
@model function logmesquite_logvash(log_weight, log_canopy_volume, log_canopy_area, log_canopy_shape, log_total_height, group)
    local beta
    for k in 1:6
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_weight .~ Normal(mean = beta[1] .+ beta[2] .* log_canopy_volume .+ beta[3] .* log_canopy_area .+ beta[4] .* log_canopy_shape .+ beta[5] .* log_total_height .+ beta[6] .* group, var = sigma^2)
end
function port_spellings(::Val{:LogMesquiteLogVASH}, args)
    log_weight = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logmesquite_logvash(; log_canopy_volume = X[:, 2], log_canopy_area = X[:, 3], log_canopy_shape = X[:, 4], log_total_height = X[:, 5], group = X[:, 6]),
            data = (; log_weight), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: logmesquite_logvolume.stan
@model function logmesquite_logvolume(log_weight, log_canopy_volume)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    log_weight .~ Normal(mean = beta[1] .+ beta[2] .* log_canopy_volume, var = sigma^2)
end
function port_spellings(::Val{:LogMesquiteLogVolume}, args)
    log_weight = Float64.(arg(args, "y"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = logmesquite_logvolume(; log_canopy_volume = X[:, 2]),
            data = (; log_weight), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: nes.stan
@model function nes(partyid7, real_ideo, race_adj, age30_44, age45_64, age65up, educ1, gender, income)
    local beta
    for k in 1:9
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    partyid7 .~ Normal(mean = beta[1] .+ beta[2] .* real_ideo .+ beta[3] .* race_adj .+ beta[4] .* age30_44 .+ beta[5] .* age45_64 .+ beta[6] .* age65up .+ beta[7] .* educ1 .+ beta[8] .* gender .+ beta[9] .* income, var = sigma^2)
end
function port_spellings(::Val{:NES1972}, args)
    partyid7 = Float64.(arg(args, "partyid7"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = nes(; real_ideo = X[:, 2], race_adj = X[:, 3], age30_44 = X[:, 4], age45_64 = X[:, 5], age65up = X[:, 6], educ1 = X[:, 7], gender = X[:, 8], income = X[:, 9]),
            data = (; partyid7), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end
port_spellings(::Val{:NES1976}, args) = port_spellings(Val(:NES1972), args)
port_spellings(::Val{:NES1980}, args) = port_spellings(Val(:NES1972), args)
port_spellings(::Val{:NES1984}, args) = port_spellings(Val(:NES1972), args)
port_spellings(::Val{:NES1988}, args) = port_spellings(Val(:NES1972), args)
port_spellings(::Val{:NES1992}, args) = port_spellings(Val(:NES1972), args)
port_spellings(::Val{:NES1996}, args) = port_spellings(Val(:NES1972), args)
port_spellings(::Val{:NES2000}, args) = port_spellings(Val(:NES1972), args)

# PosteriorDB: kidscore_interaction_c.stan
@model function kidscore_interaction_c(kid_score, c_mom_hs, c_mom_iq, inter)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* c_mom_hs .+ beta[3] .* c_mom_iq .+ beta[4] .* inter, var = sigma^2)
end
function port_spellings(::Val{:KidscoreInteractionC}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_interaction_c(; c_mom_hs = X[:, 2], c_mom_iq = X[:, 3], inter = X[:, 4]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: kidscore_interaction_c2.stan
@model function kidscore_interaction_c2(kid_score, c2_mom_hs, c2_mom_iq, inter)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* c2_mom_hs .+ beta[3] .* c2_mom_iq .+ beta[4] .* inter, var = sigma^2)
end
function port_spellings(::Val{:KidscoreInteractionC2}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_interaction_c2(; c2_mom_hs = X[:, 2], c2_mom_iq = X[:, 3], inter = X[:, 4]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: kidscore_interaction_z.stan
@model function kidscore_interaction_z(kid_score, z_mom_hs, z_mom_iq, inter)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* z_mom_hs .+ beta[3] .* z_mom_iq .+ beta[4] .* inter, var = sigma^2)
end
function port_spellings(::Val{:KidscoreInteractionZ}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_interaction_z(; z_mom_hs = X[:, 2], z_mom_iq = X[:, 3], inter = X[:, 4]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: kidscore_mom_work.stan
@model function kidscore_mom_work(kid_score, work2, work3, work4)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Uninformative()
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* work2 .+ beta[3] .* work3 .+ beta[4] .* work4, var = sigma^2)
end
function port_spellings(::Val{:KidscoreMomWork}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_mom_work(; work2 = X[:, 2], work3 = X[:, 3], work4 = X[:, 4]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: kidscore_interaction.stan
@model function kidscore_interaction(kid_score, mom_hs, mom_iq, inter)
    local beta
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    sigma ~ Cauchy(0.0, 2.5)
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* mom_hs .+ beta[3] .* mom_iq .+ beta[4] .* inter, var = sigma^2)
end
function port_spellings(::Val{:KidscoreInteraction}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_interaction(; mom_hs = X[:, 2], mom_iq = X[:, 3], inter = X[:, 4]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: kidscore_momhs.stan
@model function kidscore_momhs(kid_score, mom_hs)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    sigma ~ Cauchy(0.0, 2.5)
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* mom_hs, var = sigma^2)
end
function port_spellings(::Val{:KidscoreMomhs}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_momhs(; mom_hs = X[:, 2]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: kidscore_momiq.stan
@model function kidscore_momiq(kid_score, mom_iq)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    sigma ~ Cauchy(0.0, 2.5)
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* mom_iq, var = sigma^2)
end
function port_spellings(::Val{:KidscoreMomiq}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_momiq(; mom_iq = X[:, 2]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: kidscore_momhsiq.stan
@model function kidscore_momhsiq(kid_score, mom_hs, mom_iq)
    local beta
    for k in 1:3
        beta[k] ~ Uninformative()
    end
    sigma ~ Cauchy(0.0, 2.5)
    kid_score .~ Normal(mean = beta[1] .+ beta[2] .* mom_hs .+ beta[3] .* mom_iq, var = sigma^2)
end
function port_spellings(::Val{:KidscoreMomhsiq}, args)
    kid_score = Float64.(arg(args, "kid_score"))
    X = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = kidscore_momhsiq(; mom_hs = X[:, 2], mom_iq = X[:, 3]),
            data = (; kid_score), parameters = (:beta, :sigma), transforms = (sigma = exp,),
        ),
    ]
end

# PosteriorDB: wells_dist.stan
@model function wells_dist(switched, dist, N)
    local beta
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    for i in 1:N
        eta[i] := beta[1] + beta[2] * dist[i]
        switched[i] ~ BernoulliLogit(eta[i])
    end
end
function port_spellings(::Val{:WellsDist}, args)
    switched = Int.(arg(args, "switched"))
    dist = Float64.(arg(args, "X"))[:, 2]
    return [
        "" => (;
            generator = wells_dist(; dist, N = length(switched)),
            data = (; switched), parameters = (:beta,), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_dist100_model.stan; x is its transformed-data matrix.
@model function wells_dist100_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:1
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsDist100}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_dist100_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_dist100ars_model.stan; x is its transformed-data matrix.
@model function wells_dist100ars_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:2
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsDist100Ars}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_dist100ars_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_dae_model.stan; x is its transformed-data matrix.
@model function wells_dae_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:3
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsDAE}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_dae_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_dae_c_model.stan; x is its transformed-data matrix.
@model function wells_dae_c_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:4
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsDAEC}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_dae_c_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_daae_c_model.stan; x is its transformed-data matrix.
@model function wells_daae_c_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:5
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsDAAEC}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_daae_c_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_dae_inter_model.stan; x is its transformed-data matrix.
@model function wells_dae_inter_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:6
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsDAEInter}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_dae_inter_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_interaction_model.stan; x is its transformed-data matrix.
@model function wells_interaction_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:3
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsInteraction}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_interaction_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

# PosteriorDB: wells_interaction_c_model.stan; x is its transformed-data matrix.
@model function wells_interaction_c_model(switched, x, N)
    local beta
    alpha ~ Uninformative()
    for k in 1:3
        beta[k] ~ Uninformative()
    end
    coefficients := vcat(beta)
    eta := x * coefficients + alpha * ones(N)
    for i in 1:N
        switched[i] ~ BernoulliLogit(getindex(eta, i))
    end
end
function port_spellings(::Val{:WellsInteractionC}, args)
    switched = Int.(arg(args, "switched"))
    x = Float64.(arg(args, "X"))
    return [
        "" => (;
            generator = wells_interaction_c_model(; x, N = length(switched)),
            data = (; switched), parameters = (:alpha, :beta), transforms = (;),
        ),
    ]
end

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
