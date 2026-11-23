# This file is a part of Julia. License is MIT: https://julialang.org/license

"""
    SuiteSparse

Julia wrappers for the CHOLMOD, SPQR and UMFPACK solvers of SuiteSparse.

SparseArrays factorizes sparse matrices with its own LU and Cholesky; this package does
not change what `lu`, `cholesky`, `ldlt`, `factorize` or `\\` do on SparseArrays types.
Its factorizations are built with [`UMFPACK.lu`](@ref SuiteSparse.UMFPACK.lu),
[`CHOLMOD.cholesky`](@ref SuiteSparse.CHOLMOD.cholesky) and
[`CHOLMOD.ldlt`](@ref SuiteSparse.CHOLMOD.ldlt). It does provide `qr` of a
`SparseMatrixCSC`, which SparseArrays leaves to this package.
"""
module SuiteSparse

using SparseArrays
const increment = SparseArrays.increment
const increment! = SparseArrays.increment!
const decrement = SparseArrays.decrement
const decrement! = SparseArrays.decrement!

include("internals.jl")
include("LibSuiteSparse.jl")

# A SparseArrays that still ships a solver keeps it, and this package reexports it: a
# second copy would overwrite its methods of SparseArrays functions. The SPQR here is
# built on the CHOLMOD here, so the two come from the same package.
@static if Base.USE_GPL_LIBS
    @static if isdefined(SparseArrays, :UMFPACK)
        const UMFPACK = SparseArrays.UMFPACK
    else
        include("umfpack.jl")
    end
    @static if isdefined(SparseArrays, :CHOLMOD)
        const CHOLMOD = SparseArrays.CHOLMOD
        @static if isdefined(SparseArrays, :SPQR)
            const SPQR = SparseArrays.SPQR
        end
    else
        include("cholmod.jl")
        include("spqr.jl")
    end
end

end # module SuiteSparse
