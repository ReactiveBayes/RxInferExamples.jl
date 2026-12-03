using Pkg

length(ARGS) == 2 || error("Usage: julia setup.jl /path/to/reviewed/RxInfer.jl /path/to/new-environment")
source, environment = abspath.(ARGS)
isfile(joinpath(source, "Project.toml")) || error("RxInfer checkout not found: $source")
ispath(environment) && error("Choose a new environment directory: $environment")
mkpath(environment)
cp(joinpath(@__DIR__, "Project.toml"), joinpath(environment, "Project.toml"))
Pkg.activate(environment)
Pkg.develop(path = source)
Pkg.instantiate()
