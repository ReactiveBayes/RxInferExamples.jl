using Pkg
using Distributed
using Base.Filesystem
using ArgParse

# Parse command line arguments
function parse_commandline()
    s = ArgParseSettings()

    @add_arg_table! s begin
        "--use-dev"
        action = :store_true
        help = "Use local development version of RxInfer"
        "--use-cache"
        action = :store_true
        help = "Use cached results for notebooks"
        "--rxinfer-path"
        help = "Path to RxInfer.jl repository (overrides default ../RxInfer.jl)"
        "--environment"
        help = "Build the examples in this existing environment instead of a temporary one (it must hold every example's dependencies)"
        "--strict-env"
        action = :store_true
        help = "Fail if required environment variables are missing (use for CI)"
        "--workers"
        help = "Amount of workers to use to build the examples (defaults to Sys.CPU_THREADS)"
        arg_type = Int
        default = Sys.CPU_THREADS
        "filter"
        help = "Filter pattern for notebook names"
        required = false
    end

    return parse_args(s)
end

const ARGS = parse_commandline()
const NWORKERS = get(ARGS, "workers", Sys.CPU_THREADS)
const FILTER = get(ARGS, "filter", nothing)
const USE_DEV = ARGS["use-dev"]
const USE_CACHE = ARGS["use-cache"]
const STRICT_ENV = ARGS["strict-env"]
const CUSTOM_RXINFER_PATH = get(ARGS, "rxinfer-path", nothing)
const CUSTOM_ENVIRONMENT = get(ARGS, "environment", nothing)

if !isnothing(CUSTOM_ENVIRONMENT) && USE_DEV
    @error "--environment and --use-dev are exclusive: develop RxInfer in the given environment instead"
    exit(-1)
end

const RXINFER_PATH = if USE_DEV
    # Try to find local RxInfer development version
    rxinfer_dev = if !isnothing(CUSTOM_RXINFER_PATH)
        CUSTOM_RXINFER_PATH
    else
        joinpath(dirname(@__DIR__), "..", "RxInfer.jl")
    end

    if isdir(rxinfer_dev)
        @info "Using local development version of RxInfer from $(rxinfer_dev)"
        abspath(rxinfer_dev)
    else
        @error """
        Could not find local RxInfer development version at $(rxinfer_dev).
        Please either:
        1. Clone RxInfer.jl repository next to RxInferExamples.jl
        2. Specify path with --rxinfer-path
        3. Remove --use-dev flag to use released version
        """
        exit(-1)
    end
else
    nothing
end

## https://discourse.julialang.org/t/generation-of-documentation-fails-qt-qpa-xcb-could-not-connect-to-display/60988
## https://gr-framework.org/workstations.html#no-output
ENV["GKSwstype"] = "100"

# Activate and setup environment
Pkg.activate(@__DIR__)
Pkg.instantiate()

using Base.Filesystem

# Add worker processes if none exist
if nworkers() == 1
    addprocs(max(1, NWORKERS))
end

# Load Weave and Pkg on all workers
@everywhere using Weave
@everywhere using Pkg

# Math in the generated pages is typeset by KaTeX in the reader's browser, so broken LaTeX
# produces no build error - it just ships as raw `$...$` text. `check_math` closes that gap.
const MATH_LINT_PATH = joinpath(@__DIR__, "math_lint.jl")
@everywhere include($MATH_LINT_PATH)

## https://discourse.julialang.org/t/generation-of-documentation-fails-qt-qpa-xcb-could-not-connect-to-display/60988
## https://gr-framework.org/workstations.html#no-output
@everywhere ENV["GKSwstype"] = "100"

# Define build directories
const SOURCE_DIR = abspath(joinpath(@__DIR__, "..", "docs", "src"))
const BUILD_DIR = abspath(joinpath(SOURCE_DIR, "categories"))
const CACHE_DIR = joinpath(BUILD_DIR, "_cache")

# Create build directories if dont exist
mkpath(BUILD_DIR)
mkpath(CACHE_DIR)

@info """
Build directories:
SOURCE_DIR: $SOURCE_DIR
BUILD_DIR: $BUILD_DIR
CACHE_DIR: $CACHE_DIR
"""

# Function to copy files with exceptions
@everywhere function copy_files(src_dir, dst_dir; exclude=[])
    # Empty directory at the given path 
    rm(dst_dir, force=true, recursive=true)

    # Create destination directory if it doesn't exist
    mkpath(dst_dir)

    # Copy all files except those in exclude list
    for item in readdir(src_dir; join=true)
        basename(item) in exclude && continue

        if isfile(item)
            dst = joinpath(dst_dir, basename(item))
            @info "Copying file: $(basename(item))"
            cp(item, dst; force=true)
        elseif isdir(item)
            # Recursively copy subdirectories
            dst_subdir = joinpath(dst_dir, basename(item))
            copy_files(item, dst_subdir; exclude)
        end
    end
end

# Function to check if required environment variables are available
@everywhere function check_env_requirements(meta)
    if !hasfield(typeof(meta), :env_required) || isnothing(meta.env_required)
        return true, nothing
    end

    missing_vars = String[]
    for var in meta.env_required
        if isempty(get(ENV, var, ""))
            push!(missing_vars, var)
        end
    end

    if !isempty(missing_vars)
        return false, missing_vars
    end

    return true, nothing
end

# The range of the first line that starts with `Error:` in an output block, a fence without a
# language: Weave writes a cell's error after whatever the cell printed before it, so it need
# not open the block, as when a hidden `@assert` fails after a `println`.
@everywhere function find_error_line(mdtext)
    infence, isoutput, offset = false, false, 0
    for line in eachsplit(mdtext, '\n')
        if startswith(line, "```")
            isoutput = !infence && strip(line) == "```"
            infence = !infence
        elseif infence && isoutput && startswith(line, "Error:")
            return (offset + 1):(offset + ncodeunits(line))
        end
        offset += ncodeunits(line) + 1
    end
    return nothing
end

# Function to check markdown for error blocks
@everywhere function has_error_blocks(md_path)
    !isfile(md_path) && return true
    mdtext = read(md_path, String)

    erroridx = find_error_line(mdtext)
    if !isnothing(erroridx)
        # Extract error context window
        errwindow = 500
        errstart = reduce((idx, _) -> max(firstindex(mdtext), prevind(mdtext, idx)), 1:errwindow; init=first(erroridx))
        errend = reduce((idx, _) -> min(lastindex(mdtext), nextind(mdtext, idx)), 1:errwindow; init=last(erroridx))

        # Log the error with context
        @warn """
        Error block found in $md_path
        Error context:

        $(mdtext[errstart:errend])
        """
        return true
    end
    return false
end

# Function to fix image paths in markdown
# The problem is that Weave generates absolute image paths 
# but the Documenter wants relative paths
# this function finds absolute path in the string content 
# of the file (verbatim) and replaces it with relative paths 
@everywhere function fix_image_paths(md_path)
    content = read(md_path, String)

    # Pattern to match markdown image syntax with absolute paths
    # Matches both ![alt](path) and ![](path) formats
    pattern = r"!\[(.*?)\]\((/.*?/docs/src/categories/[^\)]+)\)"

    # Replace absolute paths with relative ones
    new_content = content
    for m in eachmatch(pattern, content)
        alt_text, abs_path = m.captures

        # Get the relative path from the markdown file to the image
        md_dir = dirname(md_path)
        img_path = normpath(abs_path)
        rel_path = relpath(img_path, md_dir)

        @info "Converting path in $(basename(md_path)):" abs_path => rel_path

        # Replace this specific match
        old_img = "![$(alt_text)]($(abs_path))"
        new_img = "![$(alt_text)]($(rel_path))"
        new_content = replace(new_content, old_img => new_img)
    end

    # Write back only if changes were made
    if content != new_content
        write(md_path, new_content)
    end
end

# Function to replace hidden block markers with HTML details tags
@everywhere function replace_hidden_blocks(content)
    # Pattern to match code blocks with hidden block markers
    # This regex captures: 
    # - The opening code fence (```julia)
    # - The hidden block start marker and its summary text
    # - The code content
    # - The hidden block end marker
    # - The closing code fence (```)
    pattern = r"(```[a-z]*\n)### EXAMPLE_HIDDEN_BLOCK_START\((.*?)\) ###(.*?)### EXAMPLE_HIDDEN_BLOCK_END ###\n(```)"s

    # Replace the matched pattern with HTML details tags around the code block
    new_content = replace(content, pattern => s -> begin
        matches = match(pattern, s)

        code_fence_open = matches.captures[1]  # ```julia\n
        summary_text = matches.captures[2]     # The summary text
        code_content = matches.captures[3]     # The code between markers
        code_fence_close = matches.captures[4] # ```

        # Add a tab character to each line of the code content
        code_content = join(filter(line -> !occursin(r"#\s*hide", line), map(line -> "\t" * line, eachline(IOBuffer(code_content)))), "\n")

        "!!! details \"Hidden block of $(summary_text) - click to expand\"\n\t$(code_fence_open)$(code_content)\n\t$(code_fence_close)"
    end)

    return new_content
end

# Removes the lines that end in `# hide` from the code blocks, as Documenter does: they run in the
# notebook, and the page shows the rest of the block and its output.
@everywhere function strip_hidden_lines(content)
    return replace(content, r"```julia\n.*?\n\s*```"s => block -> join(filter(line -> !occursin(r"#\s*hide\s*$", line), split(block, '\n')), '\n'))
end

@everywhere struct ProcessedNotebook
    notebook::String
    notebook_path::String
    output_path::String
    result::Symbol
    time_to_env_log::Float64
    time_to_build::Float64
    total_time::Float64
end

is_processing_failed(processed::ProcessedNotebook) =
    processed.result !== :skipped &&
    (processed.result === :failed || isnothing(processed.output_path) ||
     has_error_blocks(processed.output_path) || check_math(processed.output_path))
is_processing_skipped(processed::ProcessedNotebook) =
    processed.result === :skipped
is_processing_successful(processed::ProcessedNotebook) =
    !is_processing_skipped(processed) && !is_processing_failed(processed)

@everywhere ns_to_seconds(nanoseconds) = nanoseconds / 10^9

# The build's own packages, Weave among them, load from `examples/Project.toml`, stacked after
# the notebook's environment: an environment of a notebook's own holds only its packages. The
# build runs one notebook per CPU thread, so BLAS runs on one thread: with its default, the
# notebooks' threads spin-wait for each other's, and a small factorisation takes milliseconds.
@everywhere function execute_in_julia_subprocess(envdir, command)
    load_path = join(["@", @__DIR__, "@stdlib"], Sys.iswindows() ? ";" : ":")
    run(addenv(`julia --startup-file=no --threads=2,1 --gcthreads=2,1 --project=$envdir -e $command`, "JULIA_LOAD_PATH" => load_path, "OPENBLAS_NUM_THREADS" => "1"))
end

# Function to process a single notebook
@everywhere function process_notebook(envdir, notebook, build_dir, cache_dir)::ProcessedNotebook
    # Get the notebook's directory and activate its environment
    notebook_path = joinpath(@__DIR__, notebook)
    notebook_dir = dirname(notebook_path)
    notebook_name = basename(notebook_path)

    # Setup paths
    rel_path = relpath(notebook_path, @__DIR__)
    output_path = joinpath(build_dir, replace(lowercase(dirname(rel_path)), " " => "_"), "index.md")
    output_dir = dirname(output_path)
    build_input_path = joinpath(output_dir, notebook_name)

    @info """
    Notebook directory: $notebook_dir
    Files in the notebook directory: $(readdir(notebook_dir))
    Output directory: $output_dir
    """

    # Create directories if dont exist
    mkpath(output_dir)

    # Copy all the files (except for `Manifest.toml`) from the notebook directory 
    # to the build directory
    copy_files(notebook_dir, output_dir; exclude=["Manifest.toml"])

    @info """
    After copying:
    Files in output_dir: $(readdir(output_dir))
    """

    # Create notebook-specific cache directory
    notebook_cache_dir = joinpath(cache_dir, dirname(rel_path))
    mkpath(notebook_cache_dir)

    # The cache strategy is inlined inside of `@everywhere`
    cache_strategy = ifelse($USE_CACHE, :all, :refresh)

    # Change to output directory before activating
    cd(output_dir)
    @info "Working directory changed to: $(pwd())"

    @info "Processing $rel_path..."
    try
        if !isfile(joinpath(output_dir, "meta.jl"))
            error("The example is missing a meta.jl file. See contributing guide for more information.")
        end

        meta = include(joinpath(output_dir, "meta.jl"))

        # Check environment variable requirements
        env_ok, missing_vars = check_env_requirements(meta)
        if !env_ok
            if $STRICT_ENV
                error("Missing required environment variables: $(join(missing_vars, ", ")). Set STRICT_ENV=false to skip examples with missing env vars.")
            else
                @warn "Skipping $(basename(notebook_path)) - missing required environment variables: $(join(missing_vars, ", "))"
                return ProcessedNotebook(notebook, notebook_path, output_path, :skipped, 0.0, 0.0, 0.0)
            end
        end

        # Collect the notebook's own dependencies, then report their resolved versions
        # from the shared build environment. This runs in-process on purpose: spawning a
        # whole Julia process just to write `env.log` used to cost ~1.3s per notebook.
        time_to_env_log_begin = time_ns()
        notebook_dependencies = Pkg.activate(notebook_dir) do 
            collect(keys(Pkg.project().dependencies))
        end
        Pkg.activate(envdir) do
            open(joinpath(output_dir, "env.log"), "w") do envio
                Pkg.status(notebook_dependencies, io=envio)
            end
        end
        time_to_env_log_end = time_ns()

        time_to_build_begin = time_ns()
        # `wide_output = true` in `meta.jl`: the printed output is not wrapped at 75 characters
        wide_output = get(meta, :wide_output, false) === true
        execute_in_julia_subprocess(envdir, quote
            using Serialization
            using Weave
            import RxInfer
            # The picture of a model is interactive on the page: Weave alone would save it as an image
            function Base.display(report::Weave.Report, view::RxInfer.GraphPPL.ModelView)
                html = repr(MIME"text/html"(), view)
                report.rich_output *= string("\n```@raw html\n", html, "\n```\n")
                return nothing
            end
            $wide_output && Weave.set_chunk_defaults!(:wrap => false)
            weave($build_input_path;
                out_path=$output_path,
                doctype="github",
                fig_path=$output_dir,
                cache=$(QuoteNode(cache_strategy)),
                cache_path=$notebook_cache_dir,
            )
        end)
        time_to_build_end = time_ns()

        # Fix any absolute image paths in the generated markdown
        fix_image_paths(output_path)

        # Read the existing content
        content = read(output_path, String)

        # Replace hidden block markers with HTML details tags
        content = replace_hidden_blocks(content)

        # Leave the lines that end in `# hide` out of the page
        content = strip_hidden_lines(content)

        EXAMPLE_METADATA = """
        ```@meta
        EditURL="https://github.com/ReactiveBayes/RxInferExamples.jl"
        Description=\"\"\"
        $(meta.title) with RxInfer.jl
        $(meta.description)
        Check more examples and tutorials at https://examples.rxinfer.com
        \"\"\"
        ```
        """

        CONTRIBUTING_NOTE = """
        !!! note "Contributing"
            This example was automatically generated from a Jupyter notebook in the [RxInferExamples.jl](https://github.com/ReactiveBayes/RxInferExamples.jl) repository.

            We welcome and encourage contributions! You can help by:
            - Improving this example
            - Creating new examples 
            - Reporting issues or bugs
            - Suggesting enhancements

            Visit our [GitHub repository](https://github.com/ReactiveBayes/RxInferExamples.jl) to get started.
            Together we can make [RxInfer.jl](https://github.com/ReactiveBayes/RxInfer.jl) even better! 💪
        """

        # Read the environment log content
        env_log_content = read(joinpath(output_dir, "env.log"), String)

        ENVIRONMENT_NOTE = """
        !!! compat "Environment"
            This example was executed in a clean, isolated environment. Below are the exact package versions used:
            
            For reproducibility:
            - Use the same package versions when running locally
            - Report any issues with package compatibility

        ```
        $(env_log_content)
        ```
        """

        # Write the contribution note at the beginning
        write(output_path,
            """
            $EXAMPLE_METADATA
            $CONTRIBUTING_NOTE
            ---
            $content
            ---
            $CONTRIBUTING_NOTE
            ---
            $ENVIRONMENT_NOTE
            """)

        @info "Successfully processed $rel_path"
        time_to_env_log = ns_to_seconds(time_to_env_log_end - time_to_env_log_begin)
        time_to_build = ns_to_seconds(time_to_build_end - time_to_build_begin)
        return ProcessedNotebook(
            notebook,
            notebook_path,
            output_path,
            :success,
            time_to_env_log,
            time_to_build,
            time_to_env_log + time_to_build
        )
    catch e
        @error "Failed to process $rel_path" exception = (e, catch_backtrace())
        return ProcessedNotebook(notebook, notebook_path, output_path, :failed, 0.0, 0.0, 0.0)
    end
end

# Find all notebook files in the examples directory
notebook_files = String[]
for (root, dirs, files) in walkdir(@__DIR__)
    # Skip .ipynb_checkpoints directories
    filter!(d -> d != ".ipynb_checkpoints", dirs)

    for file in files
        if endswith(file, ".ipynb")
            push!(notebook_files, relpath(joinpath(root, file), @__DIR__))
        end
    end
end

@info """
Found notebooks:
$(join(["  • " * notebook for notebook in sort(notebook_files)], "\n"))
"""

# Filter notebooks if a pattern is provided
if !isnothing(FILTER)
    original_count = length(notebook_files)
    notebook_files = filter(notebook_files) do notebook
        # Only match against the notebook name, not the full path
        notebook_name = basename(notebook)
        occursin(lowercase(FILTER), lowercase(notebook_name))
    end
    filtered_count = length(notebook_files)
    if filtered_count == 0
        @error "No notebooks found matching pattern: $FILTER"
        exit(1)
    end
    @info """
    Filtered notebooks ($filtered_count / $original_count match pattern '$FILTER'):
    $(join(["  • " * notebook for notebook in sort(notebook_files)], "\n"))
    """
end

# Notebooks may opt in to being scheduled first by setting `build_priority = true` in
# their `meta.jl`. `pmap` otherwise dispatches in `walkdir` order, which lets a slow
# notebook start last and become the tail that determines total wall-clock time.
# This is a scheduling hint only - it changes wall-clock, never CPU time or output.
function meta_flag(notebook, key)
    meta_path = joinpath(@__DIR__, dirname(notebook), "meta.jl")
    # Deliberately lenient: a missing or broken `meta.jl` must not break scheduling.
    # `process_notebook` reports it properly, per notebook, with a much clearer message.
    isfile(meta_path) || return false
    try
        meta = include(meta_path)
        return get(meta, key, false) === true
    catch
        return false
    end
end

has_build_priority(notebook) = meta_flag(notebook, :build_priority)

# Notebooks may opt out of the shared build environment by setting `own_environment = true`
# in their `meta.jl`, when their dependencies cannot share one with the build's or the
# others': Reactant needs JSON 1.4 or later, which Weave excludes.
has_own_environment(notebook) = meta_flag(notebook, :own_environment)

# A temporary environment with the dependencies of `notebooks`, and the build's own with
# `build_dependencies`, under the compat entries the notebooks' `Project.toml` files give: a
# conflict then fails the build instead of resolving, say, an older RxInfer without a word. The
# entries are the environment's own compat entries, so they mean what they mean in a notebook,
# "1.6" any version from 1.6.0 below 2.0, and the build takes the latest versions they allow.
function create_environment(description, notebooks; build_dependencies = true)
    environment = mktempdir(cleanup=true)
    dependencies = build_dependencies ? Pkg.project().dependencies : Dict{String, Base.UUID}()
    compat = Dict{String, String}()

    @info """
    $description at $environment.
    The environment will be deleted automatically after the process exits.
    """
    for notebook in notebooks
        new_dependencies = Pkg.activate(joinpath(@__DIR__, dirname(notebook))) do
            Pkg.project().dependencies
        end
        merge!(dependencies, new_dependencies)
        project = Pkg.TOML.parsefile(joinpath(@__DIR__, dirname(notebook), "Project.toml"))
        for (name, entry) in get(project, "compat", Dict{String, Any}())
            name == "julia" && continue
            if get(compat, name, entry) != entry
                error("Notebooks disagree on the compat entry of $name: \"$(compat[name])\" and \"$entry\" (in $notebook)")
            end
            compat[name] = entry
        end
    end

    Pkg.activate(environment) do
        Pkg.add([Pkg.PackageSpec(name = name) for name in keys(dependencies)])
        for (name, entry) in compat
            haskey(dependencies, name) && Pkg.compat(name, entry)
        end
        Pkg.update()
        Pkg.precompile()
    end

    if !isnothing(RXINFER_PATH)
        Pkg.activate(environment) do
            @info "Adding development version of RxInfer to the temporary environment"
            Pkg.develop(path = RXINFER_PATH)

            # Developing a package does not inherit path dependencies from its Manifest.
            # Honor RxInfer's local ReactiveMP checkout when one is recorded there.
            rxinfer_manifest_path = joinpath(RXINFER_PATH, "Manifest.toml")
            if isfile(rxinfer_manifest_path)
                rxinfer_manifest = Pkg.TOML.parsefile(rxinfer_manifest_path)
                reactivemp_entries = get(get(rxinfer_manifest, "deps", Dict()), "ReactiveMP", [])
                if length(reactivemp_entries) == 1 && haskey(only(reactivemp_entries), "path")
                    reactivemp_path = normpath(RXINFER_PATH, only(reactivemp_entries)["path"])
                    @info "Adding ReactiveMP used by the development version of RxInfer" reactivemp_path
                    Pkg.develop(path = reactivemp_path)
                end
            end

            Pkg.update()
            Pkg.precompile()
        end
    end

    return environment
end

# Evaluate the flag once per notebook - `has_build_priority` includes `meta.jl`.
let prioritized = Set(filter(has_build_priority, notebook_files))
    if !isempty(prioritized)
        # `MergeSort` is stable, so notebooks keep their `walkdir` order within each
        # group and build logs stay diffable between runs.
        global notebook_files = sort(notebook_files, by=(n) -> !(n in prioritized), alg=MergeSort)
        @info """
        Scheduling $(length(prioritized)) notebook(s) first (build_priority = true in meta.jl):
        $(join(["  • " * notebook for notebook in sort(collect(prioritized))], "\n"))
        """
    end
end

if !isnothing(CUSTOM_ENVIRONMENT)
    temporary_environment = abspath(CUSTOM_ENVIRONMENT)
    @info "Using the given environment at $temporary_environment"
else
    temporary_environment = create_environment(
        "Creating temporary environment to run examples from",
        filter(!has_own_environment, notebook_files)
    )
end

# Notebooks with `own_environment = true` in their `meta.jl` are built in an environment
# of their own, made from their `Project.toml` alone.
notebook_environments = Dict(
    notebook => (
        isnothing(CUSTOM_ENVIRONMENT) && has_own_environment(notebook) ?
            create_environment("Creating an environment of its own for $notebook", [notebook]; build_dependencies = false) :
            temporary_environment
    ) for notebook in notebook_files
)

# Process notebooks in parallel
build_wall_clock_begin = time_ns()
results = pmap(
    notebook -> process_notebook(
        notebook_environments[notebook],
        notebook,
        BUILD_DIR,
        CACHE_DIR
    ),
    notebook_files
)
build_wall_clock = ns_to_seconds(time_ns() - build_wall_clock_begin)

# Split results into successful, failed, and skipped
successful_results = filter(is_processing_successful, results)
failed_results = filter(is_processing_failed, results)
skipped_results = filter(is_processing_skipped, results)

function prettify_notebook_string(result::ProcessedNotebook)
    return string(
        result.notebook,
        " (total: ", round(result.total_time, digits=2), " seconds, ",
        "env log: ", round(result.time_to_env_log, digits=2), " seconds, ",
        "build: ", round(result.time_to_build, digits=2), " seconds)"
    )
end

@info """
Processing Report:
Total notebooks: $(length(results))
Successful: $(length(successful_results))
Failed: $(length(failed_results))
Skipped: $(length(skipped_results))

$(isempty(successful_results) ? "" : "Successfully processed notebooks:\n" * join(["  • " * prettify_notebook_string(result) for result in successful_results], "\n"))
$(isempty(failed_results) ? "" : "Failed notebooks:\n" * join(["  • " * result.notebook for result in failed_results], "\n"))
$(isempty(skipped_results) ? "" : "Skipped notebooks:\n" * join(["  • " * result.notebook for result in skipped_results], "\n"))
"""

longest_to_execute_show = 10
longest_to_execute_notebooks = Iterators.take(sort(successful_results, by=(r) -> -r.total_time), longest_to_execute_show)

# Wall-clock is what a contributor actually waits for; the CPU total is the sum of the
# per-notebook times above. They differ because `pmap` runs notebooks concurrently, so
# improvements to scheduling move the former while leaving the latter untouched.
total_cpu_time = sum(result -> result.total_time, results; init=0.0)
build_speedup = build_wall_clock > 0 ? total_cpu_time / build_wall_clock : 0.0

@info """
Performance Report:
Total wall-clock time: $(round(build_wall_clock, digits=2)) seconds
Total CPU time (sum over notebooks): $(round(total_cpu_time, digits=2)) seconds
Effective parallel speedup: $(round(build_speedup, digits=2))x over $(nworkers()) worker(s)

Top ($longest_to_execute_show) longest to execute notebooks:
$(join(["  • " * prettify_notebook_string(result) for result in longest_to_execute_notebooks], "\n"))
"""

if !isempty(failed_results)
    @warn """
    Some notebooks failed to process. This might be due to:
    1. Actual errors in the notebooks
    2. Cached results causing issues

    Try running 'make clean' to clear all build artifacts and cache,
    then run the build again. If the error persists, check the notebook contents.
    """
end

if !isempty(skipped_results)
    @warn """
    Some notebooks were skipped due to missing environment variables.
    To run these examples, set the required environment variables:
    $(join(unique([join(meta.env_required, ", ") for meta in [include(joinpath(@__DIR__, dirname(result.notebook), "meta.jl")) for result in skipped_results] if hasfield(typeof(meta), :env_required) && !isnothing(meta.env_required)]), "\n"))

    Or use --strict-env flag to fail instead of skip.
    """
end

if isempty(failed_results)
    @info """
    Notebooks processed successfully! 🎉 $(isempty(skipped_results) ? "" : "(Some notebooks were skipped due to missing environment variables. See above for details.)")

    Next steps:
    Run `make docs` to generate the documentation website.
    """
end

# Print resulting file structure
function print_dir_structure(dir, prefix="")
    # Get all markdown files in current directory
    md_files = filter(f -> endswith(f, ".md"), readdir(dir))
    subdirs = sort(filter(d -> isdir(joinpath(dir, d)) && !startswith(d, "_"), readdir(dir)))

    @info "$(prefix)📁 $(basename(dir))/"
    # Print current directory if it has markdown files
    if !isempty(md_files)
        for file in sort(md_files)
            @info "$(prefix)  📄 $file"
        end
    end

    # Always process subdirectories if they exist
    for subdir in subdirs
        print_dir_structure(joinpath(dir, subdir), prefix * "  ")
    end
end

@info """
Generated source directory structure:
"""
print_dir_structure(SOURCE_DIR)

# Exit with error if any notebooks failed
exit(isempty(failed_results) ? 0 : 1)
