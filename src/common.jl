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

# dense operands of the solvers, which copy an adjoint or transpose
const StridedVecOrMatMaybeAdjOrTrans{Tv} = Union{StridedVecOrMat{Tv}, AdjOrTrans{Tv,<:StridedVecOrMat}}

# A solve writes the caller's workspace while it reads the right-hand side `B` and the
# factorization `F`, and between writes to the output `X`.
_check_workspace_aliasing(::Nothing, X, B, F) = nothing
@inline function _check_workspace_aliasing(ws, X, B, F)
    (LinearAlgebra.deepmightalias(ws, X) || LinearAlgebra.deepmightalias(ws, B) ||
        LinearAlgebra.deepmightalias(ws, F)) && _throw_workspace_aliasing()
    return nothing
end
@noinline _throw_workspace_aliasing() = throw(ArgumentError(
    "the workspace must not share memory with the output, the right-hand side or the factorization"))
