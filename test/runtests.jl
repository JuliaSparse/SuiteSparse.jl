# This file is a part of Julia. License is MIT: https://julialang.org/license

using Test

# The suites under `solvers/` are copies of SparseArrays' `test/solvers`, and all suites
# read its environment variable for comprehensive mode. `--comprehensive` also runs the
# cases the suites guard with `@static if COMPREHENSIVE`, and `solvers/issues.jl`. It is
# passed on through the environment, which child processes inherit.
if "--comprehensive" in ARGS
    ENV["SPARSEARRAYS_TEST_COMPREHENSIVE"] = "true"
end
const comprehensive = get(ENV, "SPARSEARRAYS_TEST_COMPREHENSIVE", "false") == "true"

# `orderings.jl` belongs to this package; the suites under `solvers/` need the GPL libraries
suites = ["orderings"]
@static if Base.USE_GPL_LIBS
    append!(suites, "solvers/" .* ["cholmod", "umfpack", "spqr", "solvers", "threads"])
    comprehensive && push!(suites, "solvers/issues")
end
# Any other argument selects the suites whose names, with or without `solvers/`, start with it.
selectors = filter(!startswith("-"), ARGS)
isempty(selectors) || filter!(s -> any(sel -> startswith(s, sel) || startswith(basename(s), sel), selectors), suites)

@testset "SuiteSparse" begin
    for suite in suites
        @testset "$suite" begin
            include(joinpath(@__DIR__, suite * ".jl"))
        end
    end
end
