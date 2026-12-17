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

# Throws the `ArgumentError` of the solver `alg` for the keywords `kws` of `f`, `kws` not
# empty, that it does not take, naming those it takes, `names`. Every `sparse_factorize` and
# `sparse_refactorize!` collects the keywords it does not name and calls this for them.
@noinline _throwsolverkeywords(f, alg, kws, names::Tuple{Vararg{Symbol}}) =
    throw(ArgumentError(LazyString("`", nameof(typeof(alg)), "` takes the keywords ", _keywordlist(names),
        " of `", f, "`, not ", _keywordlist(keys(kws)))))
_keywordlist(names) = join(map(n -> string('`', n, '`'), collect(names)), ", ", " and ")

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

# The forms of a sparse operand that the solvers take by converting it, as in SparseArrays,
# from its public types: views of whole columns, adjoints and transposes.
using SparseArrays: AbstractSparseMatrixCSC, AbstractSparseVector, SparseMatrixCSC
using LinearAlgebra: Transpose
const SparseMatrixCSCView{Tv,Ti} = SubArray{Tv,2,<:AbstractSparseMatrixCSC{Tv,Ti},
    Tuple{Base.Slice{Base.OneTo{Int}},I}} where {I<:AbstractUnitRange{<:Integer}}
const SparseMatrixCSCOrView{Tv,Ti} = Union{AbstractSparseMatrixCSC{Tv,Ti}, SparseMatrixCSCView{Tv,Ti}}
const SparseMatrixCSCColumnSubset{Tv,Ti} = SubArray{Tv,2,<:AbstractSparseMatrixCSC{Tv,Ti},
    Tuple{Base.Slice{Base.OneTo{Int}},I}} where {I<:AbstractVector{<:Integer}}
const SparseMatrixCSCOrColumnSubset{Tv,Ti} = Union{AbstractSparseMatrixCSC{Tv,Ti}, SparseMatrixCSCColumnSubset{Tv,Ti}}
const SparseColumnView{Tv,Ti} = SubArray{Tv,1,<:AbstractSparseMatrixCSC{Tv,Ti},Tuple{Base.Slice{Base.OneTo{Int}},Int},false}
const SparseVectorView{Tv,Ti} = SubArray{Tv,1,<:AbstractSparseVector{Tv,Ti},<:Tuple{Base.Slice{<:Base.OneTo}},false}
const SparseVectorOrView{Tv,Ti} = Union{AbstractSparseVector{Tv,Ti}, SparseColumnView{Tv,Ti}, SparseVectorView{Tv,Ti}}
const SparseVectorPartialView{Tv,Ti} = SubArray{Tv,1,<:AbstractSparseVector{Tv,Ti},<:Tuple{AbstractUnitRange},false}
const SparseMatrixCSCLazyConj = AdjOrTrans{<:Any,<:AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset}}
# a sparse right-hand side of `\`, and an operand of a product with Q
const SparseSolveRHS = Union{SparseMatrixCSCOrColumnSubset, AdjOrTrans{<:Any,<:SparseMatrixCSCOrColumnSubset},
                             SparseMatrixCSCLazyConj, SparseVectorOrView, SparseVectorPartialView}
const SparseQMatOperand = Union{SparseMatrixCSCOrView, AdjOrTrans{<:Any,<:SparseMatrixCSCOrView},
                                Transpose{<:Any,<:SparseVectorOrView}}
const SparseQVecOperand = Union{AbstractSparseVector, SparseVectorOrView, SparseVectorPartialView}

# Throw the conversion error of `copyto!(dest, vals)` before the solution is written to `dest`.
# A loop that cannot throw compiles away.
_checkconvertible(::Type{T}, vals::AbstractArray{<:T}) where {T} = nothing
function _checkconvertible(::Type{T}, vals::AbstractArray) where {T}
    for v in vals
        convert(T, v)
    end
    return nothing
end
