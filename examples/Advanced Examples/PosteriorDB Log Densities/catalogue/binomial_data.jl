# Selected public PosteriorDB fixtures; three datasets, 1086 original JSON bytes.
# Revision: 91027f9cdd13b7e76283fec3f2898f59d4b83ec4
# BSD-3-Clause notice: LICENSE.posteriordb
# Raw JSON digests checked against the pinned PosteriorDB archive before conversion.

# GLM_Binomial_data JSON SHA256: ad0ac3630f9e684b8b5b583258717d19a66bba7b9a5c86b94b0f66b876d49a9c
# https://github.com/stan-dev/posteriordb/blob/91027f9cdd13b7e76283fec3f2898f59d4b83ec4/posterior_database/data/data/GLM_Binomial_data.json.zip
function glm_binomial_data()
    return Dict{String, Any}(
        "counts" => [27, 42, 35, 55, 61, 19, 41, 74, 43, 42, 73, 37, 48, 49, 19, 72, 30, 18, 31, 71, 63, 51, 48, 73, 49, 54, 43, 59, 30, 24, 62, 55, 51, 47, 14, 27, 45, 20, 26, 19],
        "trials" => [43, 83, 53, 91, 95, 24, 62, 91, 64, 57, 97, 56, 74, 66, 28, 92, 40, 23, 46, 96, 91, 75, 71, 100, 72, 77, 64, 68, 43, 32, 97, 92, 75, 84, 22, 58, 81, 37, 45, 39],
        "year" => [-0.95, -0.9, -0.85, -0.8, -0.75, -0.7, -0.65, -0.6, -0.55, -0.5, -0.45, -0.4, -0.35, -0.3, -0.25, -0.2, -0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1],
    )
end

# surgical_data JSON SHA256: 1cb463b630377b30ab27ec89a49269f58f5a0c1841fcb9a5ebe7cc638f9d422a
# https://github.com/stan-dev/posteriordb/blob/91027f9cdd13b7e76283fec3f2898f59d4b83ec4/posterior_database/data/data/surgical_data.json.zip
function surgical_data()
    return Dict{String, Any}(
        "r" => [0, 18, 8, 46, 8, 13, 9, 31, 14, 8, 29, 24],
        "n" => [47, 148, 119, 810, 211, 196, 148, 215, 207, 97, 256, 360],
    )
end

# seeds_data JSON SHA256: d68b8b94a93c03f121ce428000bb59e265b4817fefc0681bdc748524422fe865
# https://github.com/stan-dev/posteriordb/blob/91027f9cdd13b7e76283fec3f2898f59d4b83ec4/posterior_database/data/data/seeds_data.json.zip
function seeds_data()
    return Dict{String, Any}(
        "n" => [10, 23, 23, 26, 17, 5, 53, 55, 32, 46, 10, 8, 10, 8, 23, 0, 3, 22, 15, 32, 3],
        "N" => [39, 62, 81, 51, 39, 6, 74, 72, 51, 79, 13, 16, 30, 28, 45, 4, 12, 41, 30, 51, 7],
        "x1" => [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        "x2" => [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
    )
end
