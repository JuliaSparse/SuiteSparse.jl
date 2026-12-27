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

# The version of SparseArrays' interface for solvers and orderings that this package is
# written for, `SparseArrays.sparse_solver_interface()`. Julia ships the two packages as a
# pair; a development copy of one, or one from another Julia, may be of another version, and
# is refused here, with one error, before a definition below fails for a name that
# SparseArrays does not have, or a call fails later for a method that it no longer calls. A
# SparseArrays that does not state its version is from before it did, and implements the
# first. Each solver states the version where SparseArrays asks it, which refuses a solver of
# another version when it is first used.
const SOLVER_INTERFACE = 1
const SPARSEARRAYS_STATES_INTERFACE = isdefined(SparseArrays, :sparse_solver_interface)
let implemented = SPARSEARRAYS_STATES_INTERFACE ? SparseArrays.sparse_solver_interface() : 1
    implemented in SOLVER_INTERFACE || error("SuiteSparse.jl is written for version ",
        SOLVER_INTERFACE, " of SparseArrays' interface for solvers, and the SparseArrays ",
        "that is loaded, at ", pkgdir(SparseArrays), ", implements version ", implemented,
        ". Julia ships the two as a pair: use both as it ships them, or a SuiteSparse.jl ",
        "that is written for version ", implemented, ".")
end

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
end

# SparseArrays declares these names for the code that reaches them through it. They are
# assigned here, so that they are there for the `__init__` of a package loaded later. Each
# name is written out: `juliac --trim` keeps a global of SparseArrays only where code names it.
function __init__()
    setglobal!(SparseArrays, :LibSuiteSparse, LibSuiteSparse)
    @static if Base.USE_GPL_LIBS
        setglobal!(SparseArrays, :UMFPACK, UMFPACK)
        setglobal!(SparseArrays, :CHOLMOD, CHOLMOD)
        setglobal!(SparseArrays, :SPQR, SPQR)
    end
    return
end

end # module SuiteSparse
