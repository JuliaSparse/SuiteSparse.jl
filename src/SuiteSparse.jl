# This file is a part of Julia. License is MIT: https://julialang.org/license

"""
    SuiteSparse

Julia wrappers for the CHOLMOD, SPQR and UMFPACK solvers of SuiteSparse, which give the
sparse `lu`, `cholesky`, `ldlt`, `qr` and `lq`, and the `\\` and `factorize` built on them,
for the matrices of SparseArrays, and for the AMD and COLAMD orderings of its `sparselu`.
The submodules are `UMFPACK`, `CHOLMOD`, `SPQR` and the generated bindings
`LibSuiteSparse`.
"""
module SuiteSparse

using SparseArrays

# A SparseArrays that still ships the SuiteSparse wrappers keeps them, and this package
# reexports its modules: a second copy would overwrite its methods of SparseArrays
# functions, and a second `LibSuiteSparse` would define C struct types that the pointers of
# its `CHOLMOD` do not match.
@static if isdefined(SparseArrays, :LibSuiteSparse)
    const increment = SparseArrays.increment
    const increment! = SparseArrays.increment!
    const decrement = SparseArrays.decrement
    const decrement! = SparseArrays.decrement!
    const LibSuiteSparse = SparseArrays.LibSuiteSparse
else
    include("common.jl")
    # the bindings of every library, which load it only when called
    include("LibSuiteSparse.jl")
    # AMD and COLAMD are BSD-licensed, and every build of Julia ships them
    include("orderings.jl")
end

# The solvers need the GPL libraries. This is the one place that checks for them; the files
# it includes are listed in `.ci/check-gpl-usage.jl`.
@static if Base.USE_GPL_LIBS
    @static if isdefined(SparseArrays, :LibSuiteSparse)
        const UMFPACK = SparseArrays.UMFPACK
        const CHOLMOD = SparseArrays.CHOLMOD
        const SPQR = SparseArrays.SPQR
    else
        include("umfpack.jl")
        include("cholmod.jl")
        include("spqr.jl")
        include("precompile.jl")
    end
    const SOLVERS = (; UMFPACK, CHOLMOD, SPQR)
else
    const SOLVERS = (;)
end

# SparseArrays declares these names for the code that reaches them through it. They are
# assigned here, so that they are there for the `__init__` of a package loaded later.
@static if !isdefined(SparseArrays, :LibSuiteSparse)
    function __init__()
        setglobal!(SparseArrays, :increment, increment)
        setglobal!(SparseArrays, :increment!, increment!)
        setglobal!(SparseArrays, :decrement, decrement)
        setglobal!(SparseArrays, :decrement!, decrement!)
        setglobal!(SparseArrays, :LibSuiteSparse, LibSuiteSparse)
        for (name, mod) in pairs(SOLVERS)
            setglobal!(SparseArrays, name, mod)
        end
        return
    end
end

end # module SuiteSparse
