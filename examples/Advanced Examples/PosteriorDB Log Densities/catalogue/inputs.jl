# Small, deterministic inputs. Only the eight-schools observations are the
# canonical dataset; the other fixtures are synthetic, not full-data benchmarks.
function example_inputs()
    schools = Dict{String, Any}(
        "y" => [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
        "sigma" => [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]
    )
    radon = Dict{String, Any}(
        "log_radon" => [0.2, 1.1, -0.3, 0.6],
        "county_idx" => [1, 2, 1, 2], "J" => 3
    ) # county 3 is unobserved
    # wells_dist100_model's transformed-data block rescales distance by 100.
    distance = [25.0, 70.0, 120.0, 40.0, 180.0]
    wells = Dict{String, Any}(
        "switched" => [1, 0, 0, 1, 0],
        "X" => reshape(distance ./ 100, :, 1)
    )
    rates = Dict{String, Any}("k1" => 3, "n1" => 10, "k2" => 8, "n2" => 12)
    arma = Dict{String, Any}("y" => [0.2, -0.1, 0.4, 0.8, 0.3])
    return [
        (id = "eight_schools-eight_schools_centered", input = schools, point = zeros(10)),
        (id = "eight_schools-eight_schools_noncentered", input = schools, point = zeros(10)),
        (id = "radon_mn-radon_partially_pooled_noncentered", input = radon, point = zeros(6)),
        (id = "wells_data-wells_dist100_model", input = wells, point = zeros(2)),
        (id = "Rate_2_data-Rate_2_model", input = rates, point = zeros(2)),
        (id = "arma-arma11", input = arma, point = zeros(4)),
    ]
end
