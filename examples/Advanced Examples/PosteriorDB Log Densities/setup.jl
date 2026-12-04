using Pkg

length(ARGS) in (1, 2) || error("Usage: julia setup.jl [path/to/RxInfer.jl] /path/to/new-environment")
environment = abspath(last(ARGS))
source = length(ARGS) == 2 ? abspath(first(ARGS)) : nothing
if !isnothing(source)
    isfile(joinpath(source, "Project.toml")) || error("RxInfer checkout not found: $source")
end
ispath(environment) && error("Choose a new environment directory: $environment")
mkpath(environment)
cp(joinpath(@__DIR__, "Project.toml"), joinpath(environment, "Project.toml"))
Pkg.activate(environment)
if isnothing(source)
    Pkg.add(
        PackageSpec(
            url = "https://github.com/nsiccha/RxInfer.jl",
            rev = "1c5889289f5ee2a50103d5790871363300c79554"
        )
    )
else
    Pkg.develop(path = source)
end
Pkg.instantiate()
