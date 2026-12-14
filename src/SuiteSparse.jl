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

include("common.jl")
# the bindings of every library, which load it only when called
include("LibSuiteSparse.jl")
# AMD and COLAMD are BSD-licensed, and every build of Julia ships them
include("orderings.jl")

# The solvers need the GPL libraries. This is the one place that checks for them; the files
# it includes are listed in `.ci/check-gpl-usage.jl`.
@static if Base.USE_GPL_LIBS
    include("umfpack.jl")
    include("cholmod.jl")
    include("spqr.jl")
    include("precompile.jl")
    const SOLVERS = (; UMFPACK, CHOLMOD, SPQR)
else
    const SOLVERS = (;)
end

# SparseArrays declares these names for the code that reaches them through it. They are
# assigned here, so that they are there for the `__init__` of a package loaded later.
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

end # module SuiteSparse
