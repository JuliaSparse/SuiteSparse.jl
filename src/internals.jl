# This file is a part of Julia. License is MIT: https://julialang.org/license

# Private helpers of SparseArrays that the solvers use. They are copied rather than
# imported, because SparseArrays does not promise to keep its internals.

using LinearAlgebra: LinearAlgebra

# A solve writes the caller's workspace while it reads the right-hand side `B` and the
# factorization `F`, and between writes to the output `X`.
_check_workspace_aliasing(::Nothing, X, B, F) = nothing
@inline function _check_workspace_aliasing(ws, X, B, F)
    _anyaliases(LinearAlgebra._aliasparts(ws), X, B, F) && _throw_workspace_aliasing()
    return nothing
end
# One array of the workspace at a time: `_mightalias` of the whole workspace goes through
# a closure that is not inlined for a tuple of several array types, and allocates.
_anyaliases(::Tuple{}, X, B, F) = false
@inline function _anyaliases(parts::Tuple, X, B, F)
    w = first(parts)
    return LinearAlgebra._mightalias(w, X) || LinearAlgebra._mightalias(w, B) ||
        LinearAlgebra._mightalias(w, F) || _anyaliases(Base.tail(parts), X, B, F)
end
@noinline _throw_workspace_aliasing() = throw(ArgumentError(
    "the workspace must not share memory with the output, the right-hand side or the factorization"))

# Throw the conversion error of `copyto!(dest, vals)` before a caller rewrites the pattern
# that goes with `dest`. A loop that cannot throw compiles away.
_checkconvertible(::Type{T}, vals::AbstractArray{<:T}) where {T} = nothing
function _checkconvertible(::Type{T}, vals::AbstractArray) where {T}
    for v in vals
        convert(T, v)
    end
    return nothing
end
