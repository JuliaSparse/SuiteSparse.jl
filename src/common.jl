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

# The keyword `ordering` of a factorization is one of the symbols that the solvers of
# SparseArrays share, and each solver takes those that its library has: `taken` lists them
# for the error of any other value. An order of the columns given as `name`, the keyword
# `perm` or `q`, leaves nothing for an `ordering` to find.
@noinline _throw_ordering(solver::String, f, taken::String, ordering) = throw(ArgumentError(
    lazy"`$solver` takes as the `ordering` of `$f` $taken, not $(repr(ordering))"))
@noinline _throw_order_and_ordering(name::Symbol) = throw(ArgumentError(
    lazy"`$name` is the order of the columns itself, and `ordering` a way to find one: pass one of them"))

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
