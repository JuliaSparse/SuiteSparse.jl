# This file is a part of Julia. License is MIT: https://julialang.org/license

# The helpers the solvers share, which SparseArrays held while it shipped them.

using LinearAlgebra: LinearAlgebra, AdjOrTrans

# SuiteSparse takes zero-based indices.
function increment!(A::AbstractArray{T}) where T<:Integer
    for i in eachindex(A); A[i] += oneunit(T) end
    A
end
increment(A::AbstractArray{<:Integer}) = increment!(copy(A))
function decrement!(A::AbstractArray{T}) where T<:Integer
    for i in eachindex(A); A[i] -= oneunit(T) end
    A
end
decrement(A::AbstractArray) = let y = Array(A)
    y .= y .- oneunit(eltype(A))
end

# Whether the SparseArrays that is loaded asks a factorization for its determinant, its rank
# and its estimate of the reciprocal condition number through the hooks `sparse_logabsdet`,
# `sparse_det`, `sparse_rank` and `sparse_rcond`. A factorization defines `logabsdet`, `det`,
# `rank` and `SparseArrays.rcond` for itself instead, and for a SparseArrays with the hooks
# each solver forwards them to these. This, and the methods that it guards, go once Julia
# ships a SparseArrays without the hooks.
const SPARSEARRAYS_HAS_HOOKS = isdefined(SparseArrays, :sparse_logabsdet) &&
    SparseArrays.sparse_logabsdet !== LinearAlgebra.logabsdet

# Whether the SparseArrays that is loaded asks for the default solvers by tier: the solver of
# the package that defines the eltype of a matrix first, `sparse_solver_default(f, MT)`, and
# then that of this package, `sparse_solver_default(f)`, for every matrix that it takes. For
# one that asks only by the type of the matrix, each solver defines the method of that form
# instead. This, and those methods, go once Julia ships a SparseArrays with the tiers.
const SPARSEARRAYS_HAS_TIERS = hasmethod(SparseArrays.sparse_solver_default, Tuple{Any})

# dense operands of the solvers, which copy an adjoint or transpose
const StridedVecOrMatMaybeAdjOrTrans{Tv} = Union{StridedVecOrMat{Tv}, AdjOrTrans{Tv,<:StridedVecOrMat}}

# A solve writes the caller's workspace while it reads the right-hand side `B`. Only the
# solver knows that it reads `B` then rather than a copy of it, so it checks the two here.
# SparseArrays checks the workspace against the output and the factorization before it calls
# `sparse_ldiv!`, with the same error.
_check_workspace_aliasing(::Nothing, B) = nothing
@inline function _check_workspace_aliasing(ws, B)
    LinearAlgebra.deepmightalias(ws, B) && _throw_workspace_aliasing()
    return nothing
end
@noinline _throw_workspace_aliasing() = throw(ArgumentError(
    "the workspace must not share memory with the output, the right-hand side or the factorization"))

# The forms of a sparse operand that the solvers take by converting it, as in SparseArrays,
# from its public types: views of whole columns, adjoints and transposes.
using SparseArrays: AbstractSparseMatrixCSC, AbstractSparseVector, SparseMatrixCSC
const SparseMatrixCSCColumnSubset{Tv,Ti} = SubArray{Tv,2,<:AbstractSparseMatrixCSC{Tv,Ti},
    Tuple{Base.Slice{Base.OneTo{Int}},I}} where {I<:AbstractVector{<:Integer}}
const SparseMatrixCSCOrColumnSubset{Tv,Ti} = Union{AbstractSparseMatrixCSC{Tv,Ti}, SparseMatrixCSCColumnSubset{Tv,Ti}}
const SparseColumnView{Tv,Ti} = SubArray{Tv,1,<:AbstractSparseMatrixCSC{Tv,Ti},Tuple{Base.Slice{Base.OneTo{Int}},Int},false}
const SparseVectorView{Tv,Ti} = SubArray{Tv,1,<:AbstractSparseVector{Tv,Ti},<:Tuple{Base.Slice{<:Base.OneTo}},false}
const SparseVectorOrView{Tv,Ti} = Union{AbstractSparseVector{Tv,Ti}, SparseColumnView{Tv,Ti}, SparseVectorView{Tv,Ti}}
const SparseVectorPartialView{Tv,Ti} = SubArray{Tv,1,<:AbstractSparseVector{Tv,Ti},<:Tuple{AbstractUnitRange},false}
const SparseMatrixCSCLazyConj = AdjOrTrans{<:Any,<:AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}}
# a sparse right-hand side of `\`
const SparseSolveRHS = Union{SparseMatrixCSCOrColumnSubset, AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset},
                             SparseMatrixCSCLazyConj, SparseVectorOrView, SparseVectorPartialView}

# Throw the conversion error of `copyto!(dest, vals)` before the solution is written to `dest`.
# A loop that cannot throw compiles away.
_checkconvertible(::Type{T}, vals::AbstractArray{<:T}) where {T} = nothing
function _checkconvertible(::Type{T}, vals::AbstractArray) where {T}
    for v in vals
        convert(T, v)
    end
    return nothing
end
