module PosteriorDBModels

using RxInfer
using Statistics: mean
using LinearAlgebra: Diagonal, dot
import TransformVariables

export specification, posterior_ids

# Inputs are ordinary Julia values, with string keys and matrices in their
# natural shape. No benchmark-specific JSON decoding or parameter remapping.
arg(data, name) = data[name]

include("models/core.jl")
include("models/additional.jl")
include("models/binomial.jl")
include("models/bounded.jl")
include("models/curve.jl")
include("models/dogs.jl")
include("models/flat.jl")
include("models/logit.jl")
include("models/prior.jl")
include("models/prophet.jl")
include("models/radon.jl")
include("models/regression.jl")

const NATIVE_NAMES = Dict(
    "GLMM_Poisson_data-GLMM_Poisson_model" => :GLMMPoisson,
    "GLMM_data-GLMM1_model" => :GLMM1,
    "GLM_Binomial_data-GLM_Binomial_model" => :GLMBinomial,
    "GLM_Poisson_Data-GLM_Poisson_model" => :GLMPoisson,
    "Rate_1_data-Rate_1_model" => :Rate1,
    "Rate_2_data-Rate_2_model" => :Rate2,
    "Rate_3_data-Rate_3_model" => :Rate3,
    "Rate_4_data-Rate_4_model" => :Rate4,
    "Rate_5_data-Rate_5_model" => :Rate5,
    "arK-arK" => :ArK,
    "arma-arma11" => :ARMA11,
    "diamonds-diamonds" => :Diamonds,
    "dogs-dogs" => :Dogs,
    "dogs-dogs_hierarchical" => :DogsHierarchical,
    "dogs-dogs_log" => :DogsLog,
    "dugongs_data-dugongs_model" => :Dugongs,
    "earnings-earn_height" => :EarnHeight,
    "earnings-log10earn_height" => :Log10EarnHeight,
    "earnings-logearn_height" => :LogEarnHeight,
    "earnings-logearn_height_male" => :LogEarnHeightMale,
    "earnings-logearn_interaction" => :LogEarnInteraction,
    "earnings-logearn_interaction_z" => :LogEarnInteractionZ,
    "earnings-logearn_logheight_male" => :LogEarnLogheightMale,
    "eight_schools-eight_schools_centered" => :EightSchoolsCentered,
    "eight_schools-eight_schools_noncentered" => :EightSchoolsNoncentered,
    "election88-election88_full" => :Election88,
    "irt_2pl-irt_2pl" => :IRT2PL,
    "kidiq-kidscore_interaction" => :KidscoreInteraction,
    "kidiq-kidscore_momhs" => :KidscoreMomhs,
    "kidiq-kidscore_momhsiq" => :KidscoreMomhsiq,
    "kidiq-kidscore_momiq" => :KidscoreMomiq,
    "kidiq_with_mom_work-kidscore_interaction_c" => :KidscoreInteractionC,
    "kidiq_with_mom_work-kidscore_interaction_c2" => :KidscoreInteractionC2,
    "kidiq_with_mom_work-kidscore_interaction_z" => :KidscoreInteractionZ,
    "kidiq_with_mom_work-kidscore_mom_work" => :KidscoreMomWork,
    "kilpisjarvi_mod-kilpisjarvi" => :Kilpisjarvi,
    "loss_curves-losscurve_sislob" => :LossCurveSislob,
    "lsat_data-lsat_model" => :LSAT,
    "mcycle_splines-accel_splines" => :AccelSplines,
    "mesquite-logmesquite" => :LogMesquite,
    "mesquite-logmesquite_logva" => :LogMesquiteLogVA,
    "mesquite-logmesquite_logvas" => :LogMesquiteLogVAS,
    "mesquite-logmesquite_logvash" => :LogMesquiteLogVASH,
    "mesquite-logmesquite_logvolume" => :LogMesquiteLogVolume,
    "mesquite-mesquite" => :Mesquite,
    "nes1972-nes" => :NES1972,
    "nes1976-nes" => :NES1976,
    "nes1980-nes" => :NES1980,
    "nes1984-nes" => :NES1984,
    "nes1988-nes" => :NES1988,
    "nes1992-nes" => :NES1992,
    "nes1996-nes" => :NES1996,
    "nes2000-nes" => :NES2000,
    "nes_logit_data-nes_logit_model" => :NESLogit,
    "ovarian-logistic_regression_rhs" => :LogisticRHSOvarian,
    "pilots-pilots" => :Pilots,
    "prostate-logistic_regression_rhs" => :LogisticRHSProstate,
    "radon_all-radon_county_intercept" => :RadonCountyInterceptAll,
    "radon_all-radon_hierarchical_intercept_centered" => :RadonHierarchicalInterceptCAll,
    "radon_all-radon_hierarchical_intercept_noncentered" => :RadonHierarchicalInterceptNCAll,
    "radon_all-radon_partially_pooled_centered" => :RadonPartiallyPooledCAll,
    "radon_all-radon_partially_pooled_noncentered" => :RadonPartiallyPooledNCAll,
    "radon_all-radon_pooled" => :RadonPooledAll,
    "radon_all-radon_variable_intercept_centered" => :RadonVariableInterceptCAll,
    "radon_all-radon_variable_intercept_noncentered" => :RadonVariableInterceptNCAll,
    "radon_all-radon_variable_intercept_slope_centered" => :RadonVariableInterceptSlopeCAll,
    "radon_all-radon_variable_intercept_slope_noncentered" => :RadonVariableInterceptSlopeNCAll,
    "radon_all-radon_variable_slope_centered" => :RadonVariableSlopeCAll,
    "radon_all-radon_variable_slope_noncentered" => :RadonVariableSlopeNCAll,
    "radon_mn-radon_county_intercept" => :RadonCountyInterceptMN,
    "radon_mn-radon_hierarchical_intercept_centered" => :RadonHierarchicalInterceptCMN,
    "radon_mn-radon_hierarchical_intercept_noncentered" => :RadonHierarchicalInterceptNCMN,
    "radon_mn-radon_partially_pooled_centered" => :RadonPartiallyPooledCMN,
    "radon_mn-radon_partially_pooled_noncentered" => :RadonPartiallyPooledNCMN,
    "radon_mn-radon_pooled" => :RadonPooledMN,
    "radon_mn-radon_variable_intercept_centered" => :RadonVariableInterceptCMN,
    "radon_mn-radon_variable_intercept_noncentered" => :RadonVariableInterceptNCMN,
    "radon_mn-radon_variable_intercept_slope_centered" => :RadonVariableInterceptSlopeCMN,
    "radon_mn-radon_variable_intercept_slope_noncentered" => :RadonVariableInterceptSlopeNCMN,
    "radon_mn-radon_variable_slope_centered" => :RadonVariableSlopeCMN,
    "radon_mn-radon_variable_slope_noncentered" => :RadonVariableSlopeNCMN,
    "radon_mod-radon_county" => :RadonCounty,
    "rats_data-rats_model" => :Rats,
    "rstan_downloads-prophet" => :Prophet,
    "sblrc-blr" => :SblrcBLR,
    "sblri-blr" => :SblriBLR,
    "seeds_data-seeds_centered_model" => :SeedsCentered,
    "seeds_data-seeds_model" => :Seeds,
    "seeds_data-seeds_stanified_model" => :SeedsStanified,
    "sesame_data-sesame_one_pred_a" => :SesameOnePred,
    "surgical_data-surgical_model" => :SurgicalModel,
    "wells_data-wells_daae_c_model" => :WellsDAAEC,
    "wells_data-wells_dae_c_model" => :WellsDAEC,
    "wells_data-wells_dae_inter_model" => :WellsDAEInter,
    "wells_data-wells_dae_model" => :WellsDAE,
    "wells_data-wells_dist" => :WellsDist,
    "wells_data-wells_dist100_model" => :WellsDist100,
    "wells_data-wells_dist100ars_model" => :WellsDist100Ars,
    "wells_data-wells_interaction_c_model" => :WellsInteractionC,
    "wells_data-wells_interaction_model" => :WellsInteraction,
)

posterior_ids() = sort!(collect(keys(NATIVE_NAMES)))

"""
    specification(posterior_id, data)

Return `(generator, data, parameters, transforms)` for an implemented posterior.
`data` contains the prepared model inputs named in its adapter (see catalogue.csv).
Matrices are Julia matrices, not JSON encodings. This does not fetch datasets or
apply every original Stan transformed-data block. Use the six examples as complete
small inputs; inspect each adapter before supplying a different dataset.
"""
function specification(posterior_id::AbstractString, data::AbstractDict)
    name = get(NATIVE_NAMES, posterior_id, nothing)
    isnothing(name) && throw(ArgumentError("No native model exported for $posterior_id"))
    return last(only(port_spellings(Val(name), data)))
end

end
