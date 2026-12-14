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
# its `CHOLMOD` do not match. The files in `src/solvers` are copies of SparseArrays', and
# are loaded once SparseArrays no longer ships them. Everything that needs the GPL
# libraries is in `src/solvers` and `test/solvers`.
@static if isdefined(SparseArrays, :LibSuiteSparse)
    const increment = SparseArrays.increment
    const increment! = SparseArrays.increment!
    const decrement = SparseArrays.decrement
    const decrement! = SparseArrays.decrement!
    const LibSuiteSparse = SparseArrays.LibSuiteSparse
    @static if Base.USE_GPL_LIBS
        const UMFPACK = SparseArrays.UMFPACK
        const CHOLMOD = SparseArrays.CHOLMOD
        const SPQR = SparseArrays.SPQR
    end
else
    include("common.jl")
    # the bindings of every library, which load it only when called
    include("solvers/LibSuiteSparse.jl")
    # AMD and COLAMD are BSD-licensed, and every build of Julia ships them
    include("orderings.jl")
    @static if Base.USE_GPL_LIBS
        include("solvers/umfpack.jl")
        include("solvers/cholmod.jl")
        include("solvers/spqr.jl")
        include("solvers/precompile.jl")
    end

    # SparseArrays declares these names for the code that reaches them through it. They are
    # assigned here, so that they are there for the `__init__` of a package loaded later.
    function __init__()
        setglobal!(SparseArrays, :increment, increment)
        setglobal!(SparseArrays, :increment!, increment!)
        setglobal!(SparseArrays, :decrement, decrement)
        setglobal!(SparseArrays, :decrement!, decrement!)
        setglobal!(SparseArrays, :LibSuiteSparse, LibSuiteSparse)
        @static if Base.USE_GPL_LIBS
            setglobal!(SparseArrays, :UMFPACK, UMFPACK)
            setglobal!(SparseArrays, :CHOLMOD, CHOLMOD)
            setglobal!(SparseArrays, :SPQR, SPQR)
        end
        return
    end
end

end # module SuiteSparse
