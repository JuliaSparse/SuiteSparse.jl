# This file is a part of Julia. License is MIT: https://julialang.org/license

module SPQR

import Base: \, *, /
using Base: require_one_based_indexing
using LinearAlgebra
using LinearAlgebra: AbstractQ, AdjOrTrans, AdjointQ, AdjointAbsVec, TransposeAbsVec, AdjointFactorization, copy_similar
using ..LibSuiteSparse: SuiteSparseQR_C, SuiteSparseQR_i_C

# ordering options */
const ORDERING_FIXED   = Int32(0)
const ORDERING_NATURAL = Int32(1)
const ORDERING_COLAMD  = Int32(2)
const ORDERING_GIVEN   = Int32(3) # only used for C/C++ interface
const ORDERING_CHOLMOD = Int32(4) # CHOLMOD best-effort (COLAMD, METIS,...)
const ORDERING_AMD     = Int32(5) # AMD(A'*A)
const ORDERING_METIS   = Int32(6) # metis(A'*A)
const ORDERING_DEFAULT = Int32(7) # SuiteSparseQR default ordering
const ORDERING_BEST    = Int32(8) # try COLAMD, AMD, and METIS; pick best
const ORDERING_BESTAMD = Int32(9) # try COLAMD and AMD; pick best#
const ORDERINGS = [ORDERING_FIXED, ORDERING_NATURAL, ORDERING_COLAMD, ORDERING_CHOLMOD,
                   ORDERING_AMD, ORDERING_METIS, ORDERING_DEFAULT, ORDERING_BEST,
                   ORDERING_BESTAMD]

# Let [m n] = size of the matrix after pruning singletons.  The default
# ordering strategy is to use COLAMD if m <= 2*n.  Otherwise, AMD(A'A) is
# tried.  If there is a high fill-in with AMD then try METIS(A'A) and take
# the best of AMD and METIS. METIS is not tried if it isn't installed.

using ..SparseArrays
using ..SparseArrays: getcolptr, getrowval, getnzval, AbstractSparseMatrixCSC
import .._check_workspace_aliasing, .._throwsolverkeywords, ..SparseQMatOperand, ..SparseQVecOperand
import ..SparseArrays: sparse_matrixtype, sparse_factorize, sparse_solver_default
using ..SparseArrays: SparseSolver, SparseFactorization
import ..SparseArrays: sparse_ldiv!, sparse_rank, sparse_workspace
struct SPQRSolver <: SparseSolver end
using ..CHOLMOD
using ..CHOLMOD: change_stype!, free!

import ..LibSuiteSparse: cholmod_l_free, cholmod_free

# Release a permutation that SPQR allocated, through the Common that counts its memory,
# and clear the handle so that it is released once.
function _free_perm!(ref::Ref{Ptr{Ti}}, len::Integer) where {Ti<:CHOLMOD.ITypes}
    p = ref[]
    p == C_NULL && return nothing
    ref[] = C_NULL
    Ti === Int64 ?
        cholmod_l_free(len, sizeof(Ti), p, CHOLMOD.getcommon(Ti)) :
        cholmod_free(len, sizeof(Ti), p, CHOLMOD.getcommon(Ti))
    return nothing
end
_free_perm!(::Ptr{Cvoid}, ::Integer) = nothing

# Copy a permutation that SPQR allocated into a one-based vector and release it. A null
# handle is the identity, returned as an empty vector.
function _take_perm!(ref::Ref{Ptr{Ti}}, len::Integer) where {Ti<:CHOLMOD.ITypes}
    p = ref[]
    p == C_NULL && return Vector{Ti}()
    v = Vector{Ti}(undef, len)
    for i in 1:len
        @inbounds v[i] = unsafe_load(p, i) + 1
    end
    _free_perm!(ref, len)
    return v
end

function _qr!(ordering::Integer, tol::Real, econ::Integer, getCTX::Integer,
        A::Sparse{Tv, Ti},
        Bsparse::Union{Sparse{Tv, Ti}                      , Ptr{Cvoid}} = C_NULL,
        Bdense::Union{Dense{Tv}                        , Ptr{Cvoid}} = C_NULL,
        Zsparse::Union{Ref{Ptr{CHOLMOD.cholmod_sparse}}  , Ptr{Cvoid}} = C_NULL,
        Zdense::Union{Ref{Ptr{CHOLMOD.cholmod_dense}}  , Ptr{Cvoid}} = C_NULL,
        R::Union{Ref{Ptr{CHOLMOD.cholmod_sparse}}        , Ptr{Cvoid}} = C_NULL,
        E::Union{Ref{Ptr{Ti}}    , Ptr{Cvoid}} = C_NULL,
        H::Union{Ref{Ptr{CHOLMOD.cholmod_sparse}}        , Ptr{Cvoid}} = C_NULL,
        HPinv::Union{Ref{Ptr{Ti}}, Ptr{Cvoid}} = C_NULL,
        HTau::Union{Ref{Ptr{CHOLMOD.cholmod_dense}}    , Ptr{Cvoid}} = C_NULL) where {Ti<:CHOLMOD.ITypes, Tv<:Union{Float64, ComplexF64}}

    ordering ∈ ORDERINGS || throw(ArgumentError(
        "unknown SPQR ordering $ordering; use one of the SPQR.ORDERING_* constants"))

    spqr_call = Ti === Int32 ? SuiteSparseQR_i_C : SuiteSparseQR_C
    AA   = unsafe_load(pointer(A))
    m, n = AA.nrow, AA.ncol
    local rnk
    try
        rnk = CHOLMOD.@checked spqr_call(
            ordering,       # all, except 3:given treated as 0:fixed
            tol,            # columns with 2-norm <= tol treated as 0
            econ,           # e = max(min(m,econ),rank(A))
            getCTX,         # 0: Z=C (e-by-k), 1: Z=C', 2: Z=X (e-by-k)
            A,              # m-by-n sparse matrix to factorize
            Bsparse,        # sparse m-by-k B
            Bdense,         # dense  m-by-k B
            # /* outputs: */
            Zsparse,        # sparse Z
            Zdense,         # dense Z
            R,              # e-by-n sparse matrix */
            E,              # size n column perm, NULL if identity */
            H,              # m-by-nh Householder vectors
            HPinv,          # size m row permutation
            HTau,           # 1-by-nh Householder coefficients
            CHOLMOD.getcommon(Ti)) # /* workspace and parameters */

        if rnk < 0
            # A negative status has already been raised by `@checked`, so what is
            # left is a failure SPQR reports through its return value only.
            throw(CHOLMOD.CHOLMODException(string("SuiteSparseQR failed on a ", m, "×", n,
                " matrix: rank ", rnk, ", status ", CHOLMOD.getcommon(Ti)[].status)))
        end
    catch
        # the caller frees the matrices it asked for; the permutations are owned here
        _free_perm!(E, n)
        _free_perm!(HPinv, m)
        rethrow()
    end

    _E = _take_perm!(E, n)
    _HPinv = _take_perm!(HPinv, m)

    return rnk, _E, _HPinv
end

struct QRSparseQ{Tv,Ti<:Integer} <: AbstractQ{Tv}
    factors::SparseMatrixCSC{Tv,Ti}
    τ::Vector{Tv}
    n::Int # Number of columns in original matrix
end

Base.size(Q::QRSparseQ) = (size(Q.factors, 1), size(Q.factors, 1))
# the arrays `Q` is stored in, for LinearAlgebra's aliasing checks
LinearAlgebra.aliasparts(Q::QRSparseQ) =
    (LinearAlgebra.aliasparts(Q.factors)..., LinearAlgebra.aliasparts(Q.τ)...)
# columns of the thin Q, which is the row count of R; SPQR stores only the reflectors it needs
_thinwidth(Q::QRSparseQ) = min(size(Q.factors, 1), Q.n)

Matrix{T}(Q::QRSparseQ) where {T} = lmul!(Q, Matrix{T}(I, size(Q, 1), min(size(Q, 1), Q.n)))
QRSparseQ{T}(Q::QRSparseQ) where {T} =
    QRSparseQ(convert(SparseMatrixCSC{T}, Q.factors), convert(Vector{T}, Q.τ), Q.n)
Base.convert(::Type{AbstractQ{T}}, Q::QRSparseQ) where {T} = QRSparseQ{T}(Q)

# Struct for storing sparse QR from SPQR such that
# A[invperm(rpivinv), cpiv] = (I - factors[:,1]*τ[1]*factors[:,1]')*...*(I - factors[:,k]*τ[k]*factors[:,k]')*R
# with k = size(factors, 2).
"""
    SPQR.QRSparse{Tv,Ti} <: Factorization{Tv}

The QR factorization of a sparse matrix computed by SPQR, returned by
[`qr`](@ref SPQR.qr). SPQR's output is copied into Julia arrays, so `F` holds
no memory owned by the C library. `Ti` is `Int32` or `Int64` (only `Int32` on 32-bit
systems); see `qr` for the element types.

| Property | Description                                                      |
|:---------|:-----------------------------------------------------------------|
| `F.Q`    | orthogonal factor, stored as sparse Householder reflectors       |
| `F.R`    | upper trapezoidal `SparseMatrixCSC`                              |
| `F.prow` | row permutation `Vector`                                         |
| `F.pcol` | column permutation `Vector`                                      |

They satisfy `F.Q * F.R == A[F.prow, F.pcol]`, where `F.Q` is square and only its leading
columns enter the product.

`F` supports `\\` and `ldiv!` for least squares and minimum-norm solutions, `rank`, `copy`,
and `F'`, which is the LQ factorization
`AdjointQRSparse` of `A'`. `ldiv!`, with `F`
or `F'`, takes an optional [`SPQR.SpqrWS`](@ref SuiteSparse.SPQR.SpqrWS), which
`SparseArrays.sparse_workspace(F)` returns, to avoid allocating. `F` is never modified once
`qr` has returned and a solve only reads it, so
several tasks can solve with one `F` at the same time.

# Examples
```jldoctest
julia> A = sparse([1.0 0.0; 1.0 1.0; 0.0 1.0]);

julia> F = qr(A);

julia> propertynames(F)
(:R, :Q, :prow, :pcol)

julia> F.Q * F.R ≈ A[F.prow, F.pcol]
true
```
"""
struct QRSparse{Tv,Ti} <: SparseFactorization{Tv,Ti}
    factors::SparseMatrixCSC{Tv,Ti}
    τ::Vector{Tv}
    R::SparseMatrixCSC{Tv,Ti}
    Q::QRSparseQ{Tv,Ti}
    cpiv::Vector{Ti}
    rpivinv::Vector{Ti}
end

function QRSparse{Tv}(F::QRSparse{<:Number, Ti}) where {Tv, Ti}
    newfactors = convert(SparseMatrixCSC{Tv}, F.factors)
    newτ = convert(Vector{Tv}, F.τ)
    newR = convert(SparseMatrixCSC{Tv}, F.R)
    newQ = QRSparseQ{Tv,Ti}(newfactors, newτ, size(newR, 2))
    return QRSparse{Tv,Ti}(newfactors, newτ, newR, newQ, F.cpiv, F.rpivinv)
end

Base.size(F::QRSparse) = (size(F.factors, 1), size(F.R, 2))
function Base.size(F::QRSparse, i::Integer)
    if i == 1
        return size(F.factors, 1)
    elseif i == 2
        return size(F.R, 2)
    elseif i > 2
        return 1
    else
        throw(ArgumentError("second argument must be positive"))
    end
end

# From SPQR manual p. 6
_default_tol(A::AbstractSparseMatrixCSC) =
    20*sum(size(A))*eps()*maximum((norm(view(A, :, i)) for i in axes(A, 2)); init=0.0)

# Return the pointer held by `r` and clear `r`, transferring ownership to the caller.
function _take!(r::Ref{Ptr{T}}) where T
    p = r[]
    r[] = C_NULL
    return p
end

# Copy the entries of a dense CHOLMOD array into a Vector and free it. A `Dense` wrapper
# would free through the native-Int Common, but SPQR allocated `ptr` in the Common of `Ti`.
function _take_dense_vec!(ptr::Ptr{CHOLMOD.cholmod_dense}, ::Type{Tv}, ::Type{Ti}) where {Tv, Ti}
    try
        d = unsafe_load(ptr)
        x = Ptr{Tv}(d.x)
        v = Vector{Tv}(undef, d.nrow * d.ncol)
        k = 0
        for j in 1:d.ncol, i in 1:d.nrow
            v[k += 1] = unsafe_load(x, (j - 1) * d.d + i)
        end
        return v
    finally
        free!(ptr, Ti)
    end
end

# SPQR returns no column permutation for ORDERING_FIXED. It then leaves the columns it
# finds dependent in place, so that R is a staircase whose leading block need not be
# triangular. Move those columns to the end, as the other orderings do, so that the
# leading rank(R) columns of R are triangular.
function _fixed_pivots(R::SparseMatrixCSC{Tv, Ti}) where {Tv, Ti}
    live = Ti[]
    dead = Ti[]
    k = 0
    for j in axes(R, 2)
        r = nzrange(R, j)
        if !isempty(r) && getrowval(R)[last(r)] > k
            k = getrowval(R)[last(r)]
            push!(live, j)
        else
            push!(dead, j)
        end
    end
    p = [live; dead]
    return p, issorted(p) ? R : R[:, p]
end

"""
    qr(A::SparseMatrixCSC; tol=_default_tol(A), ordering=ORDERING_DEFAULT) -> QRSparse

Compute the `QR` factorization of a sparse matrix `A`. Fill-reducing row and column permutations
are used such that `F.R = F.Q'*A[F.prow,F.pcol]`. The main application of this type is to
solve least squares or underdetermined problems with [`\\`](@ref). The function calls the C library SPQR[^ACM933].

- `tol`: a column whose norm falls to `tol` or below during the factorization is treated
  as zero, which is how rank deficiency is detected. The default is
  `20 * (m + n) * eps() * maximum(norm, eachcol(A))` for an `m × n` matrix.
- `ordering`: the fill-reducing column ordering, one of the constants
  `SPQR.ORDERING_DEFAULT` (SPQR's choice), `ORDERING_FIXED` and `ORDERING_NATURAL` (no
  fill-reducing ordering), `ORDERING_COLAMD`, `ORDERING_AMD` (on `A'A`), `ORDERING_METIS`,
  `ORDERING_CHOLMOD`, `ORDERING_BEST` (the best of COLAMD, AMD and METIS) and
  `ORDERING_BESTAMD` (the best of COLAMD and AMD). With `ORDERING_FIXED`, `F.pcol` is the
  identity unless `A` is rank deficient, in which case the columns that SPQR finds
  dependent are moved to the end.

!!! note
    Solves with the returned `QRSparse` object only read it, so several tasks can solve
    with one object at the same time.

!!! note
    `qr(A::SparseMatrixCSC)` uses the SPQR library that is part of [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse),
    which only works in double precision. For any other element type, `qr` factorizes a
    [`Float64`](@ref) or `ComplexF64` copy of `A`. For `Float16`, `Float32`, `ComplexF16`
    and `ComplexF32` the factors are then converted back, so the returned `QRSparse` has
    the element type of `A` but was computed in double precision and needs temporary
    storage for the double-precision copies of `A` and of the factors. Integer and other
    non-floating-point element types return a `Float64` factorization, and floating-point
    types wider than `Float64` throw an `ArgumentError`.

# Examples
```jldoctest
julia> A = sparse([1,2,3,4], [1,1,2,2], [1.0,1.0,1.0,1.0])
4×2 SparseMatrixCSC{Float64, Int64} with 4 stored entries:
 1.0   ⋅
 1.0   ⋅
  ⋅   1.0
  ⋅   1.0

julia> qr(A)
SuiteSparse.SPQR.QRSparse{Float64, Int64}
Q factor:
4×4 SuiteSparse.SPQR.QRSparseQ{Float64, Int64}:
 -0.707107   0.0        0.0       -0.707107
  0.0       -0.707107  -0.707107   0.0
  0.0       -0.707107   0.707107   0.0
 -0.707107   0.0        0.0        0.707107
R factor:
2×2 SparseMatrixCSC{Float64, Int64} with 2 stored entries:
 -1.41421      ⋅
     ⋅     -1.41421
Row permutation:
4-element Vector{Int64}:
 1
 3
 4
 2
Column permutation:
2-element Vector{Int64}:
 1
 2
```

[^ACM933]: Foster, L. V., & Davis, T. A. (2013). Algorithm 933: Reliable Calculation of Numerical Rank, Null Space Bases, Pseudoinverse Solutions, and Basic Solutions Using SuitesparseQR. ACM Trans. Math. Softw., 40(1). [doi:10.1145/2513109.2513116](https://doi.org/10.1145/2513109.2513116)
"""
LinearAlgebra.qr(::SparseMatrixCSC{Tv,Ti}) where {Ti<:CHOLMOD.ITypes,Tv<:Union{Float64,ComplexF64}}
# documents the method of SparseArrays, which calls the one below
function _spqr(A::SparseMatrixCSC{Tv, Ti}; tol=_default_tol(A), ordering=ORDERING_DEFAULT) where {Ti<:CHOLMOD.ITypes, Tv<:Union{Float64, ComplexF64}}
    # Initialize all output pointers to NULL so that the frees below never
    # see garbage if SPQR returns without writing one of them.
    R     = Ref{Ptr{CHOLMOD.cholmod_sparse}}(C_NULL)
    E     = Ref{Ptr{Ti}}(C_NULL)
    H     = Ref{Ptr{CHOLMOD.cholmod_sparse}}(C_NULL)
    HPinv = Ref{Ptr{Ti}}(C_NULL)
    HTau  = Ref{Ptr{CHOLMOD.cholmod_dense}}(C_NULL)

    # Factorize and wrap the C-allocated outputs in one `try` so that anything
    # SPQR has written is freed whether the factorization or the wrapping
    # throws. Each wrapper constructor frees its own pointer if it throws (or
    # owns it via a finalizer once constructed), but the siblings that have not
    # been wrapped yet would leak, so hand each pointer over by clearing its Ref
    # first and free whatever is still held in a Ref before rethrowing.
    local p, hpinv, R_, factors, τ
    try
        # SPQR doesn't accept symmetric matrices so we explicitly set the stype
        _, p, hpinv = _qr!(ordering, tol, 0, 0, Sparse(A, 0),
            C_NULL, C_NULL, C_NULL, C_NULL,
            R, E, H, HPinv, HTau)
        R_ = SparseMatrixCSC{Tv, Ti}(Sparse{Tv, Ti}(_take!(R)))
        factors = SparseMatrixCSC{Tv, Ti}(Sparse{Tv, Ti}(_take!(H)))
        τ = _take_dense_vec!(_take!(HTau), Tv, Ti)
    catch
        R[] != C_NULL && free!(R[], Ti)
        H[] != C_NULL && free!(H[], Ti)
        HTau[] != C_NULL && free!(HTau[], Ti)
        rethrow()
    end
    R = SparseMatrixCSC{Tv, Ti}(min(size(A)...),
                                size(R_, 2),
                                getcolptr(R_),
                                getrowval(R_),
                                getnzval(R_))
    if isempty(p)
        p, R = _fixed_pivots(R)
    end

    return QRSparse(factors, τ, R,
                    QRSparseQ(factors, τ, size(R, 2)),
                    p, hpinv)
end

const SPQRDirect = Union{Float64,ComplexF64}
const SPQRNarrow = Union{Float16,Float32,ComplexF16,ComplexF32}
function sparse_factorize(f::typeof(qr), alg::SPQRSolver, A::SparseMatrixCSC{<:SPQRDirect};
                          tol=_default_tol(A), ordering=ORDERING_DEFAULT, kws...)
    isempty(kws) || _throwsolverkeywords(f, alg, kws, (:tol, :ordering))
    return _spqr(A; tol, ordering)
end
function sparse_factorize(f::typeof(qr), alg::SPQRSolver, A::SparseMatrixCSC{T,Ti}; tol=_default_tol(A),
                          ordering=ORDERING_DEFAULT, kws...) where {T<:SPQRNarrow,Ti}
    isempty(kws) || _throwsolverkeywords(f, alg, kws, (:tol, :ordering))
    return QRSparse{T}(_spqr(convert(SparseMatrixCSC{T<:Real ? Float64 : ComplexF64,Ti}, A); tol, ordering))
end
sparse_matrixtype(::typeof(qr), ::SPQRSolver, ::Type{MT}) where {T<:Union{SPQRDirect,SPQRNarrow},Ti<:CHOLMOD.ITypes,MT<:SparseMatrixCSC{T,Ti}} = MT
# SPQR takes, as UMFPACK does, the integers and rationals that `float` makes a `Float64`, and
# no other eltype: a `Real` such as a dual number or `BigFloat`, or an abstract eltype, is not
# converted to `Float64`
const SPQRConvert = Union{Bool,Base.BitInteger,Rational{<:Base.BitInteger}}
sparse_matrixtype(::typeof(qr), ::SPQRSolver, ::Type{<:SparseMatrixCSC{<:SPQRConvert,Ti}}) where {Ti<:CHOLMOD.ITypes} =
    SparseMatrixCSC{Float64,Ti}
sparse_matrixtype(::typeof(qr), ::SPQRSolver, ::Type{<:SparseMatrixCSC{<:Complex{<:SPQRConvert},Ti}}) where {Ti<:CHOLMOD.ITypes} =
    SparseMatrixCSC{ComplexF64,Ti}
# the default for exactly the matrices that SPQR takes, which leaves any other, such as one of
# `BigFloat`, to LinearAlgebra's generic QR factorization
sparse_solver_default(f::typeof(qr), ::Type{MT}) where {MT<:SparseMatrixCSC} =
    sparse_matrixtype(f, SPQRSolver(), MT) === nothing ? nothing : SPQRSolver()


# Q is the product of the reflectors I - τ[l] * h_l * h_l', the columns h_l of `Q.factors`.
# One kernel applies them to the rows of a matrix X from the right, X * op(Q), or with
# `trans`, X * transpose(op(Q)), which is the left product op(Q) * B for X = transpose(B).
# It reads each reflector once for every four rows, whose sums it keeps in registers, or with
# `blocked`, updates for each entry h_i of the reflector the column X[:, i] at once, which is
# faster for many rows when that column is contiguous.
function _reflectrows!(X::AbstractMatrix, Q::QRSparseQ, adj::Bool, trans::Bool, blocked::Bool)
    H, τ = Q.factors, Q.τ
    # the row indices of `factors` are columns of X, which the loops below read unchecked
    size(X, 2) == size(H, 1) || throw(DimensionMismatch(lazy"Q is $(size(H, 1))×$(size(H, 1)), but the operand has $(size(X, 2)) columns"))
    S = promote_type(eltype(X), eltype(H))
    k = size(X, 1)
    # X * Q takes H_1 first, and X * transpose(Q) H_n first; the adjoint reverses both
    order = adj == trans ? axes(H, 2) : reverse(axes(H, 2))
    if !blocked
        for l in order
            τl = adj ? τ[l]' : τ[l]
            r = 1
            while r + 3 <= k
                _reflectrows!(X, H, l, τl, trans, r, Val(4), S)
                r += 4
            end
            # the rows left, fewer than four
            n = k - r + 1
            n == 3 ? _reflectrows!(X, H, l, τl, trans, r, Val(3), S) :
            n == 2 ? _reflectrows!(X, H, l, τl, trans, r, Val(2), S) :
            n == 1 ? _reflectrows!(X, H, l, τl, trans, r, Val(1), S) : nothing
        end
        return X
    end
    Hp, Hi, Hx = getcolptr(H), getrowval(H), getnzval(H)
    w = Vector{S}(undef, k)
    @inbounds for l in order
        fill!(w, zero(S))
        for p in Hp[l]:(Hp[l+1] - 1)
            i, h = Hi[p], trans ? conj(Hx[p]) : Hx[p]
            for r in 1:k
                w[r] += X[r, i] * h
            end
        end
        τl = adj ? τ[l]' : τ[l]
        for r in 1:k
            w[r] = τl * w[r]
        end
        for p in Hp[l]:(Hp[l+1] - 1)
            i, h = Hi[p], trans ? Hx[p] : conj(Hx[p])
            for r in 1:k
                X[r, i] -= w[r] * h
            end
        end
    end
    return X
end
# the reflector `l` applied to the rows `r:r+N-1` of X, whose sums are kept in registers
@inline function _reflectrows!(X, H, l, τl, trans, r, ::Val{N}, ::Type{S}) where {N,S}
    Hp, Hi, Hx = getcolptr(H), getrowval(H), getnzval(H)
    s = ntuple(_ -> zero(S), Val(N))
    @inbounds for p in Hp[l]:(Hp[l+1] - 1)
        i, h = Hi[p], trans ? conj(Hx[p]) : Hx[p]
        s = _addrows(s, X, r, i, h)
    end
    s = map(x -> τl * x, s)
    @inbounds for p in Hp[l]:(Hp[l+1] - 1)
        i, h = Hi[p], trans ? Hx[p] : conj(Hx[p])
        for j in 1:N
            X[r + j - 1, i] -= s[j] * h
        end
    end
    return X
end
# a function of its own, so that the closure does not capture the `s` it reassigns
@inline _addrows(s::NTuple{N}, X, r, i, h) where {N} =
    ntuple(j -> @inbounds(s[j] + X[r + j - 1, i] * h), Val(N))
# `blocked` pays for more than `_QROWS` rows, and `lmul!` copies B to its transpose for it
# when the reflectors hold at least `_QCOPY` entries for each row of B, so that the copy is a
# small part of the work. Both crossovers were measured.
const _QROWS = 15
const _QCOPY = 16

function _qlmul!(Q::QRSparseQ, A::StridedVecOrMat, adj::Bool)
    LinearAlgebra.checkaliasing(A, Q)
    if size(A, 1) != size(Q, 1)
        throw(DimensionMismatch("size(Q) = $(size(Q)) but size(A) = $(size(A))"))
    end
    if size(A, 2) > _QROWS && nnz(Q.factors) >= _QCOPY * size(A, 1)
        transpose!(A, _reflectrows!(copy(transpose(A)), Q, adj, true, true))
    else
        _reflectrows!(transpose(A), Q, adj, true, false)
    end
    return A
end
function _qrmul!(A::StridedMatrix, Q::QRSparseQ, adj::Bool)
    LinearAlgebra.checkaliasing(A, Q)
    if size(A, 2) != size(Q, 1)
        throw(DimensionMismatch("size(Q) = $(size(Q)) but size(A) = $(size(A))"))
    end
    return _reflectrows!(A, Q, adj, false, size(A, 1) > _QROWS)
end
LinearAlgebra.lmul!(Q::QRSparseQ, A::StridedVecOrMat) = _qlmul!(Q, A, false)
LinearAlgebra.lmul!(adjQ::AdjointQ{<:Any,<:QRSparseQ}, A::StridedVecOrMat) = _qlmul!(parent(adjQ), A, true)
LinearAlgebra.rmul!(A::StridedMatrix, Q::QRSparseQ) = _qrmul!(A, Q, false)
LinearAlgebra.rmul!(A::StridedMatrix, adjQ::AdjointQ{<:Any,<:QRSparseQ}) = _qrmul!(A, parent(adjQ), true)

# A vector is a column, so it is multiplied by Q from the right only when Q is 1×1.
function LinearAlgebra.rmul!(a::StridedVector, Q::Union{QRSparseQ,AdjointQ{<:Any,<:QRSparseQ}})
    rmul!(reshape(a, length(a), 1), Q)
    return a
end

function (*)(Q::QRSparseQ, b::AbstractVector)
    TQb = promote_type(eltype(Q), eltype(b))
    QQ = convert(AbstractQ{TQb}, Q)
    if size(Q.factors, 1) == length(b)
        bnew = copy_similar(b, TQb)
    elseif _thinwidth(Q) == length(b)
        bnew = [b; zeros(TQb, size(Q.factors, 1) - length(b))]
    else
        throw(DimensionMismatch("vector must have length either $(size(Q.factors, 1)) or $(_thinwidth(Q))"))
    end
    lmul!(QQ, bnew)
end
function (*)(Q::QRSparseQ, B::AbstractMatrix)
    TQB = promote_type(eltype(Q), eltype(B))
    QQ = convert(AbstractQ{TQB}, Q)
    if size(Q.factors, 1) == size(B, 1)
        Bnew = copy_similar(B, TQB)
    elseif _thinwidth(Q) == size(B, 1)
        Bnew = [B; zeros(TQB, size(Q.factors, 1) - size(B,1), size(B, 2))]
    else
        throw(DimensionMismatch("first dimension of matrix must have size either $(size(Q.factors, 1)) or $(_thinwidth(Q))"))
    end
    lmul!(QQ, Bnew)
end
function (*)(A::AbstractMatrix, adjQ::AdjointQ{<:Any,<:QRSparseQ})
    Q = parent(adjQ)
    TAQ = promote_type(eltype(A), eltype(adjQ))
    adjQQ = convert(AbstractQ{TAQ}, adjQ)
    if size(A,2) == size(Q.factors, 1)
        AA = copy_similar(A, TAQ)
        return rmul!(AA, adjQQ)
    elseif size(A,2) == _thinwidth(Q)
        return rmul!([A zeros(TAQ, size(A, 1), size(Q.factors, 1) - _thinwidth(Q))], adjQQ)
    else
        throw(DimensionMismatch("matrix A has dimensions $(size(A)) but Q-matrix has dimensions $(size(adjQ))"))
    end
end
(*)(u::AdjointAbsVec, Q::AdjointQ{<:Any,<:QRSparseQ}) = (Q'u')'

# Q is dense in general, so apply the reflectors to a dense copy of the operand rather
# than materialize Q, as for LinearAlgebra's Q types in sparsematrix.jl.
for Q in (:QRSparseQ, :(AdjointQ{<:Any,<:QRSparseQ}))
    @eval begin
        (*)(Q::$Q, B::SparseQMatOperand) = Q * Matrix(B)
        (*)(Q::$Q, b::SparseQVecOperand) = Q * Vector(b)
        (*)(A::SparseQMatOperand, Q::$Q) = Matrix(A) * Q
        (*)(a::SparseQVecOperand, Q::$Q) = Vector(a) * Q
    end
end

# `getfield` rather than `F.rpivinv`: a recursive `getproperty` call is not inferred.
@inline function Base.getproperty(F::QRSparse, d::Symbol)
    if d === :prow
        return invperm(getfield(F, :rpivinv))
    elseif d === :pcol
        return getfield(F, :cpiv)
    else
        getfield(F, d)
    end
end

function Base.propertynames(F::QRSparse, private::Bool=false)
    public = (:R, :Q, :prow, :pcol)
    private ? ((public ∪ fieldnames(typeof(F)))...,) : public
end

"""
    copy(F::QRSparse)

Return an independent copy of `F`, with its own factors and permutations. `deepcopy(F)`
does the same. Solving in parallel does not need a copy: tasks can share one `F`.
"""
function Base.copy(F::QRSparse)
    factors = copy(F.factors)
    τ = copy(F.τ)
    QRSparse(factors, τ, copy(F.R), QRSparseQ(factors, τ, F.Q.n), copy(F.cpiv),
             copy(F.rpivinv))
end
Base.copy(F::AdjointFactorization{<:Any,<:QRSparse}) = AdjointFactorization(copy(parent(F)))
Base.copy(F::LinearAlgebra.TransposeFactorization{<:Any,<:QRSparse}) =
    LinearAlgebra.TransposeFactorization(copy(parent(F)))

# the arrays the factorization is stored in, for LinearAlgebra's aliasing checks; `Q`
# holds `factors` and `τ`
LinearAlgebra.aliasparts(F::QRSparse) =
    (LinearAlgebra.aliasparts(getfield(F, :factors))..., LinearAlgebra.aliasparts(getfield(F, :τ))...,
     LinearAlgebra.aliasparts(getfield(F, :R))..., LinearAlgebra.aliasparts(getfield(F, :cpiv))...,
     LinearAlgebra.aliasparts(getfield(F, :rpivinv))...)

function Base.show(io::IO, mime::MIME{Symbol("text/plain")}, F::QRSparse)
    summary(io, F); println(io)
    println(io, "Q factor:")
    show(io, mime, F.Q)
    println(io, "\nR factor:")
    show(io, mime, F.R)
    println(io, "\nRow permutation:")
    show(io, mime, F.prow)
    println(io, "\nColumn permutation:")
    show(io, mime, F.pcol)
end

# the numerical rank of the matrix that `F` factorizes, for the `tol` given to `qr`, which
# SparseArrays' `rank` of `F`, `F'` and `transpose(F)` returns
sparse_rank(F::QRSparse) = reduce(max, view(getrowval(F.R), 1:nnz(F.R)), init = eltype(getrowval(F.R))(0))


# With a real lhs and complex rhs with the same precision, we can reinterpret
# the complex rhs as a real rhs with twice the number of columns
#
# This definition is similar to the definition in factorization.jl except that
# here we have to use \ instead of ldiv! because of limitations in SPQR

"""
    SPQR.AdjointQRSparse{Tv}

The LQ factorization of a sparse matrix, returned by `lq`
and by the adjoint of a [`QRSparse`](@ref SuiteSparse.SPQR.QRSparse). It is an alias for
`AdjointFactorization{Tv,<:QRSparse{Tv}}`, a lazy wrapper that shares the data of the QR
factorization `F'` of `A'`.

| Property | Description                                                 |
|:---------|:------------------------------------------------------------|
| `F.L`    | lower trapezoidal `SparseMatrixCSC`, a copy of `F'.R'`      |
| `F.Q`    | orthogonal factor, the adjoint of `F'.Q`                    |
| `F.prow` | row permutation `Vector`                                    |
| `F.pcol` | column permutation `Vector`                                 |

They satisfy `F.L * F.Q == A[F.prow, F.pcol]`. `F` supports `\\`, `ldiv!` and `rank`.
"""
const AdjointQRSparse{Tv} = AdjointFactorization{Tv,<:QRSparse{Tv}}

# `lq` of a sparse matrix, in SparseArrays, is the adjoint of this package's `qr` of its adjoint

@inline function Base.getproperty(F::AdjointQRSparse, d::Symbol)
    P = getfield(F, :parent)
    d === :L && return copy(adjoint(getfield(P, :R)))
    d === :Q && return adjoint(getfield(P, :Q))
    d === :prow && return getfield(P, :cpiv)
    d === :pcol && return invperm(getfield(P, :rpivinv))
    return getfield(F, d)
end
Base.propertynames(F::AdjointQRSparse, private::Bool=false) =
    private ? (:L, :Q, :prow, :pcol, :parent) : (:L, :Q, :prow, :pcol)

function Base.show(io::IO, mime::MIME{Symbol("text/plain")}, F::AdjointQRSparse)
    summary(io, F); println(io)
    println(io, "L factor:")
    show(io, mime, F.L)
    println(io, "\nQ factor:")
    show(io, mime, F.Q)
    println(io, "\nRow permutation:")
    show(io, mime, F.prow)
    println(io, "\nColumn permutation:")
    show(io, mime, F.pcol)
end

# A factorization in a narrower eltype converts to a wider one, as a dense factorization does,
# so that `\` and `/` solve a right-hand side of that eltype in its precision
LinearAlgebra.Factorization{T}(F::QRSparse) where {T} = QRSparse{T}(F)
LinearAlgebra.Factorization{T}(F::QRSparse{T}) where {T} = F

"""
    SPQR.SpqrWS(F::QRSparse)

Scratch space for `ldiv!(x, F, b; workspace)`, which makes repeated solves allocation-free.
`SparseArrays.sparse_workspace(F)` returns one, as for any sparse factorization.
Without it, `ldiv!` allocates its scratch space on each call. A workspace grows as needed,
so it can be reused with any factorization of the same element type, but not by two calls
at once. It must not share memory with `x`, `b` or `F`.
"""
struct SpqrWS{Tv}
    w::Vector{Tv}
end
# the array the workspace is stored in, for the aliasing checks
LinearAlgebra.aliasparts(ws::SpqrWS) = (ws.w,)
SpqrWS(F::QRSparse{Tv}) where {Tv} = SpqrWS{Tv}(Tv[])
SpqrWS(F::LinearAlgebra.AdjointFactorization{<:Any,<:QRSparse}) = SpqrWS(parent(F))
SpqrWS(F::LinearAlgebra.TransposeFactorization{<:Any,<:QRSparse}) = SpqrWS(parent(F))
sparse_workspace(F::QRSparse) = SpqrWS(F)
Base.similar(ws::SpqrWS{Tv}) where {Tv} = SpqrWS{Tv}(similar(ws.w))

function _get_ldiv_workspace(workspace, F::QRSparse{Tv}, B::StridedVecOrMat) where Tv
    m, n = size(F)
    k = ndims(B) == 1 ? 1 : size(B, 2)
    wrows = max(m, n)
    wlen = wrows * k
    ws = workspace === nothing ? Vector{Tv}(undef, wlen) : workspace.w
    length(ws) == wlen || resize!(ws, wlen)

    # Reshape into matrix. Note that we use ReshapedArray here instead of
    # reshape() to avoid allocations later when taking a view.
    W = Base.ReshapedArray(ws, (wrows, k), ())
    return W
end

"""
    (\\)(F::QRSparse, B::StridedVecOrMat)

Solve the least squares problem ``\\min\\|Ax - b\\|^2`` or the linear system of equations
``Ax=b`` when `F` is the sparse QR factorization of ``A``. A basic solution is returned
when the problem is underdetermined; `A \\ b` and `factorize(A) \\ b` instead return the
minimum-norm solution through `lq`, as for dense matrices.

# Examples
```jldoctest
julia> A = sparse([1,2,4], [1,1,1], [1.0,1.0,1.0], 4, 2)
4×2 SparseMatrixCSC{Float64, Int64} with 3 stored entries:
 1.0  ⋅
 1.0  ⋅
  ⋅   ⋅
 1.0  ⋅

julia> qr(A)\\fill(1.0, 4)
2-element Vector{Float64}:
 1.0
 0.0
```
"""
(\)(F::QRSparse, B::AbstractVecOrMat)

function _ldiv_qr!(X::StridedVecOrMat{T}, F::QRSparse{T}, B::StridedVecOrMat{T},
                   workspace::Union{Nothing,SpqrWS{T}}) where {T}
    LinearAlgebra.checkaliasing(X, F) # X may be B, which is read into the workspace first
    _check_workspace_aliasing(workspace, X, B, F)
    if size(F, 1) != size(B, 1)
        throw(DimensionMismatch("size(F) = $(size(F)) but size(B) = $(size(B))"))
    end
    if size(F, 2) != size(X, 1)
        throw(DimensionMismatch("size(F) = $(size(F)) but size(X) = $(size(X))"))
    end
    if size(X, 2) != size(B, 2)
        throw(DimensionMismatch("size(X) = $(size(X)) but size(B) = $(size(B))"))
    end

    rnk = sparse_rank(F)
    m = size(F, 1)
    n = size(F, 2)

    W = _get_ldiv_workspace(workspace, F, B)

    # Apply left permutation to B and store in W
    for j in axes(B, 2)
        for i in 1:length(F.rpivinv)
            W[F.rpivinv[i], j] = B[i, j]
        end
    end

    # Make a view into W corresponding to the size of B
    W0 = @view W[Base.OneTo(m), :]

    # Apply Q' to permuted B
    lmul!(adjoint(F.Q), W0)

    # Solve R*X = Q'*P*B
    #
    # We call generic_trimatdiv! directly instead of going through
    # ldiv!(UpperTriangular(R_sub), ...) for two reasons:
    # 1. UpperTriangular requires a square matrix, but F.R is m×n
    #    so we can only take a column view R[:, 1:rnk] (which is
    #    m×rnk, not square). A row+column view R[1:rnk, 1:rnk]
    #    would be square but doesn't match SparseMatrixCSCView,
    #    causing dispatch to a slow generic fallback.
    # 2. generic_trimatdiv! is what UpperTriangular ldiv! dispatches
    #    to anyway — calling it directly with uploc='U', isunitc='N',
    #    tfun=identity is equivalent. The back-substitution loop
    #    iterates over axes(B,1) = 1:rnk and searchsortedlast
    #    excludes entries with row > j, so the extra rows in the
    #    column view are never accessed.
    W_rnk = @view(W0[Base.OneTo(rnk), :])
    LinearAlgebra.generic_trimatdiv!(W_rnk, 'U', 'N', identity,
                                     @view(F.R[:, Base.OneTo(rnk)]), W_rnk)

    # Apply right permutation: scatter solved rows into X using cpiv directly.
    # Zero X first so free variables (beyond rank) are zero in the basic solution.
    fill!(X, zero(T))
    for j in axes(W, 2)
        for i in 1:rnk
            X[F.cpiv[i], j] = W[i, j]
        end
    end

    return X
end

"""
    (\\)(F::AdjointFactorization{<:Any,<:QRSparse}, B::StridedVecOrMat)

Solve the underdetermined system ``A^*x=b`` when `F` is the sparse QR factorization of the
tall matrix ``A``, i.e. `F = qr(A)` with `size(A, 1) >= size(A, 2)`. The minimum-norm
solution is returned, as dense `\\` does; when ``A`` is rank deficient and the system has
no solution, it is the minimum-norm least-squares solution. Overdetermined systems are not
supported here as they would require a factorization of ``A^*`` rather than of ``A``.

# Examples
```jldoctest
julia> A = sparse([1,2,3,4,1,2,3,4], [1,1,1,1,2,2,2,2], [1.0,1.0,1.0,1.0,1.0,-1.0,1.0,-1.0])
4×2 SparseMatrixCSC{Float64, Int64} with 8 stored entries:
 1.0   1.0
 1.0  -1.0
 1.0   1.0
 1.0  -1.0

julia> x = qr(A)'\\[4.0, 0.0]
4-element Vector{Float64}:
 1.0
 1.0
 1.0
 1.0

julia> A'x
2-element Vector{Float64}:
 4.0
 0.0
```
"""
(\)(F::AdjointQRSparse, B::AbstractVecOrMat)

function _ldiv_qr!(X::StridedVecOrMat{T}, Fadj::AdjointQRSparse{T}, B::StridedVecOrMat{T},
                   workspace::Union{Nothing,SpqrWS{T}}) where {T}
    LinearAlgebra.checkaliasing(X, Fadj)
    _check_workspace_aliasing(workspace, X, B, Fadj)
    F = parent(Fadj)
    m, n = size(F)
    # Solving A'x = b for a wide A would be an overdetermined problem requiring a
    # least-squares solve with R', which the triangular solve below cannot provide
    if m < n
        throw(DimensionMismatch("overdetermined systems are not supported"))
    end
    if n != size(B, 1)
        throw(DimensionMismatch("size(Fadj) = $(size(Fadj)) but size(B) = $(size(B))"))
    end
    if m != size(X, 1)
        throw(DimensionMismatch("size(Fadj) = $(size(Fadj)) but size(X) = $(size(X))"))
    end
    if size(X, 2) != size(B, 2)
        throw(DimensionMismatch("size(X) = $(size(X)) but size(B) = $(size(B))"))
    end

    rnk = sparse_rank(F)

    # With A[prow, pcol] == Q*R we have A' == Pcol*R'*Q'*Prow, so x = Prow'*Q*(R' \ Pcol'*b)
    W = _get_ldiv_workspace(workspace, F, B)

    # Gather the column permutation of B into the leading n rows of W
    for j in axes(W, 2)
        for i in 1:n
            W[i, j] = B[F.cpiv[i], j]
        end
    end

    W_rnk = @view(W[Base.OneTo(rnk), :])
    if 0 < rnk < n
        # A is rank deficient, so Pcol'*B need not lie in the range of R', and a
        # triangular solve with the leading block would drop the equations past the
        # rank. The leading rnk rows of R have full row rank, so R[1:rnk, :]'*W = Pcol'*B
        # has a unique least-squares solution, which their QR factorization gives.
        Rl = copy(adjoint(F.R[Base.OneTo(rnk), :]))
        W_rnk .= qr(Rl) \ @view(W[Base.OneTo(n), :])
    else
        # Solve R'*W = Pcol'*B by forward substitution. See the ldiv! above for why
        # generic_trimatdiv! is called directly rather than through LowerTriangular.
        LinearAlgebra.generic_trimatdiv!(W_rnk, 'U', 'N', adjoint,
                                         @view(F.R[:, Base.OneTo(rnk)]), W_rnk)
    end

    # Zero the free variables so that Q*W is the minimum-norm least-squares solution
    for j in axes(W, 2)
        for i in (rnk + 1):m
            W[i, j] = zero(T)
        end
    end

    # Multiply by Q and undo the row permutation, i.e. X[prow] = Q*W. W has
    # exactly m rows, which is what Q acts on.
    lmul!(F.Q, W)
    for j in axes(W, 2)
        for i in 1:m
            X[i, j] = W[F.rpivinv[i], j]
        end
    end

    return X
end

# SparseArrays solves with `F`, `F'` and `transpose(F)` through this, for any right-hand side
sparse_ldiv!(X::StridedVecOrMat{T}, F::QRSparse{T}, B::StridedVecOrMat{T}, op;
              workspace::Union{Nothing,SpqrWS{T}} = nothing) where {T} =
    _qrsolve!(X, F, B, op, workspace)
_qrsolve!(X, F, B, ::typeof(identity), workspace) = _ldiv_qr!(X, F, B, workspace)
_qrsolve!(X, F, B, ::typeof(adjoint), workspace) = _ldiv_qr!(X, F', B, workspace)
# transpose(A) == conj(A'), so a transposed solve is a conjugated adjoint solve
_qrsolve!(X, F::QRSparse{<:Real}, B, ::typeof(transpose), workspace) = _ldiv_qr!(X, F', B, workspace)
_qrsolve!(X, F::QRSparse{<:Complex}, B, ::typeof(transpose), workspace) =
    conj!(_ldiv_qr!(X, F', conj(B), workspace))

end # module
