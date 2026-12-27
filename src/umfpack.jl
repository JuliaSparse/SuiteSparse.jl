# This file is a part of Julia. License is MIT: https://julialang.org/license

module UMFPACK

export UmfpackLU

public rcond, UMFPACKSolver, UmfpackWS

import Base: (\), getproperty, show, size
using LinearAlgebra
using LinearAlgebra: AdjOrTrans, HermOrSym
import LinearAlgebra: Factorization, AdjointFactorization, TransposeFactorization,
    checksquare, det, logabsdet, lu, lu!, ldiv!

using SparseArrays
using SparseArrays: getcolptr, getrowval, getnzval, AbstractSparseMatrixCSC
import .._checkconvertible
import .._check_workspace_aliasing
import .._throw_ordering, .._throw_order_and_ordering, .._ordering_symbol
import SparseArrays: nnz, sparse_matrixtype, sparse_factorize, sparse_solver_default, sparse_ldiv!, sparse_refactorize!,
    sparse_det, sparse_logabsdet, sparse_rcond, sparse_workspace
using SparseArrays: throw_solver_keywords
using SparseArrays: SparseFactorization
using SparseArrays: SparseSolver

import Serialization: AbstractSerializer, deserialize, serialize
using Serialization

import ..increment, ..increment!, ..decrement

using ..LibSuiteSparse
import ..LibSuiteSparse:
    umfpack_dl_defaults,
    umfpack_dl_report_control,
    umfpack_dl_report_info,
    ## Type of solve
    UMFPACK_A,        # Ax=b
    UMFPACK_At,       # adjoint(A)x=b
    UMFPACK_Aat,      # transpose(A)x=b
    UMFPACK_Pt_L,     # adjoint(P)Lx=b
    UMFPACK_L,        # Lx=b
    UMFPACK_Lt_P,     # adjoint(L)Px=b
    UMFPACK_Lat_P,    # transpose(L)Px=b
    UMFPACK_Lt,       # adjoint(L)x=b
    UMFPACK_Lat,      # transpose(L)x=b
    UMFPACK_U_Qt,     # U*adjoint(Q)x=b
    UMFPACK_U,        # Ux=b
    UMFPACK_Q_Ut,     # Q*adjoint(U)x=b
    UMFPACK_Q_Uat,    # Q*transpose(U)x=b
    UMFPACK_Ut,       # adjoint(U)x=b
    UMFPACK_Uat,      # transpose(U)x=b
    ## Sizes of Control and Info arrays for returning information from solver
    UMFPACK_INFO,
    UMFPACK_CONTROL,
    # index of the info array in ZERO BASED indexing
    UMFPACK_RCOND,
    # index of the control arrays in ZERO BASED indexing
    UMFPACK_PRL,
    UMFPACK_DENSE_ROW,
    UMFPACK_DENSE_COL,
    UMFPACK_PIVOT_TOLERANCE,
    UMFPACK_BLOCK_SIZE,
    UMFPACK_ORDERING,
    UMFPACK_FIXQ,
    UMFPACK_AMD_DENSE,
    UMFPACK_AGGRESSIVE,
    UMFPACK_SINGLETONS,
    UMFPACK_ALLOC_INIT,
    UMFPACK_SYM_PIVOT_TOLERANCE,
    UMFPACK_SCALE,
    UMFPACK_FRONT_ALLOC_INIT,
    UMFPACK_DROPTOL,
    UMFPACK_IRSTEP,
    UMFPACK_STRATEGY,
    # the strategies and the orderings that the keyword `ordering` of `lu` sets
    UMFPACK_STRATEGY_UNSYMMETRIC,
    UMFPACK_STRATEGY_SYMMETRIC,
    UMFPACK_ORDERING_AMD,
    UMFPACK_ORDERING_NONE,
    UMFPACK_DEFAULT_FIXQ,
    ## Status codes
    UMFPACK_OK,
    UMFPACK_WARNING_singular_matrix,
    UMFPACK_WARNING_determinant_underflow,
    UMFPACK_WARNING_determinant_overflow,
    UMFPACK_ERROR_out_of_memory,
    UMFPACK_ERROR_invalid_Numeric_object,
    UMFPACK_ERROR_invalid_Symbolic_object,
    UMFPACK_ERROR_argument_missing,
    UMFPACK_ERROR_n_nonpositive,
    UMFPACK_ERROR_invalid_matrix,
    UMFPACK_ERROR_different_pattern,
    UMFPACK_ERROR_invalid_system,
    UMFPACK_ERROR_invalid_permutation,
    UMFPACK_ERROR_internal_error,
    UMFPACK_ERROR_file_IO,
    UMFPACK_ERROR_ordering_failed

# Julia uses one based indexing so here we are
const JL_UMFPACK_PRL = UMFPACK_PRL + 1
const JL_UMFPACK_DENSE_ROW = UMFPACK_DENSE_ROW + 1
const JL_UMFPACK_DENSE_COL = UMFPACK_DENSE_COL + 1
const JL_UMFPACK_PIVOT_TOLERANCE = UMFPACK_PIVOT_TOLERANCE + 1
const JL_UMFPACK_BLOCK_SIZE = UMFPACK_BLOCK_SIZE + 1
const JL_UMFPACK_ORDERING = UMFPACK_ORDERING + 1
const JL_UMFPACK_FIXQ = UMFPACK_FIXQ + 1
const JL_UMFPACK_AMD_DENSE = UMFPACK_AMD_DENSE + 1
const JL_UMFPACK_AGGRESSIVE = UMFPACK_AGGRESSIVE + 1
const JL_UMFPACK_SINGLETONS = UMFPACK_SINGLETONS + 1
const JL_UMFPACK_ALLOC_INIT = UMFPACK_ALLOC_INIT + 1
const JL_UMFPACK_SYM_PIVOT_TOLERANCE = UMFPACK_SYM_PIVOT_TOLERANCE + 1
const JL_UMFPACK_SCALE = UMFPACK_SCALE + 1
const JL_UMFPACK_FRONT_ALLOC_INIT = UMFPACK_FRONT_ALLOC_INIT + 1
const JL_UMFPACK_DROPTOL = UMFPACK_DROPTOL + 1
const JL_UMFPACK_IRSTEP = UMFPACK_IRSTEP + 1
const JL_UMFPACK_STRATEGY = UMFPACK_STRATEGY + 1
const JL_UMFPACK_RCOND = UMFPACK_RCOND + 1

struct MatrixIllConditionedException <: Exception
    msg::String
end

function umferror(status::Integer)
    if status==UMFPACK_OK
        return
    elseif status==UMFPACK_WARNING_singular_matrix
        throw(LinearAlgebra.SingularException(0))
    elseif status==UMFPACK_WARNING_determinant_underflow
        throw(MatrixIllConditionedException("the determinant is nonzero but underflowed"))
    elseif status==UMFPACK_WARNING_determinant_overflow
        throw(MatrixIllConditionedException("the determinant overflowed"))
    elseif status==UMFPACK_ERROR_out_of_memory
        throw(OutOfMemoryError())
    elseif status==UMFPACK_ERROR_invalid_Numeric_object
        throw(ArgumentError("invalid UMFPack numeric object"))
    elseif status==UMFPACK_ERROR_invalid_Symbolic_object
        throw(ArgumentError("invalid UMFPack symbolic object"))
    elseif status==UMFPACK_ERROR_argument_missing
        throw(ArgumentError("a required argument to UMFPack is missing"))
    elseif status==UMFPACK_ERROR_n_nonpositive
        throw(ArgumentError("the number of rows or columns of the matrix must be greater than zero"))
    elseif status==UMFPACK_ERROR_invalid_matrix
        throw(ArgumentError("invalid matrix"))
    elseif status==UMFPACK_ERROR_different_pattern
        throw(ArgumentError("pattern of the matrix changed"))
    elseif status==UMFPACK_ERROR_invalid_system
        throw(ArgumentError("invalid sys argument provided to UMFPack solver"))
    elseif status==UMFPACK_ERROR_invalid_permutation
        throw(ArgumentError("invalid permutation"))
    elseif status==UMFPACK_ERROR_file_IO
        throw(ErrorException("error saving / loading UMFPack decomposition"))
    elseif status==UMFPACK_ERROR_ordering_failed
        throw(ErrorException("the ordering method failed"))
    elseif status==UMFPACK_ERROR_internal_error
        throw(ErrorException("an internal error has occurred, of unknown cause"))
    else
        throw(ErrorException("unknown UMFPack error code: $status"))
    end
end

macro isok(A)
    :(umferror($(esc(A))))
end

# `umfpack_*_get_determinant` computes the determinant also when it warns: zero for a
# singular matrix, and the zero or infinity it underflows or overflows to, as dense `det`
function _det_status(status::Integer)
    status == UMFPACK_WARNING_singular_matrix ||
        status == UMFPACK_WARNING_determinant_underflow ||
        status == UMFPACK_WARNING_determinant_overflow || umferror(status)
    return nothing
end

if Sys.WORD_SIZE == 64
    const UmfpackIndexTypes = (:Int32, :Int64)
    const UMFITypes = Union{Int32, Int64}
else
    const UmfpackIndexTypes = (:Int32,)
    const UMFITypes = Int32
end

const UMFVTypes = Union{Float64,ComplexF64}

## UMFPACK

function show_umf_ctrl(control::Vector{Float64}, level::Real = 2.0)
    old_prt::Float64 = control[1]
    control[1] = Float64(level)
    try
        umfpack_dl_report_control(control)
    finally
        control[1] = old_prt
    end
    return nothing
end

function show_umf_info(control::Vector{Float64}, info::Vector{Float64}, level::Real = 2.0)
    old_prt::Float64 = control[1]
    control[1] = Float64(level)
    try
        umfpack_dl_report_info(control, info)
    finally
        control[1] = old_prt
    end
    return nothing
end

mutable struct Numeric{Tv,Ti}
    p::Ptr{Cvoid}
    function Numeric{Tv, Ti}(p) where {Tv<:UMFVTypes, Ti<:UMFITypes}
        return finalizer(new{Tv, Ti}(p)) do num
            umfpack_free_numeric(num, Tv, Ti)
            num.p = C_NULL
        end
    end
end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, num::Numeric) = num.p

mutable struct Symbolic{Tv, Ti}
    p::Ptr{Cvoid}
    function Symbolic{Tv, Ti}(p) where {Tv<:UMFVTypes, Ti<:UMFITypes}
        return finalizer(new{Tv, Ti}(p)) do sym
            umfpack_free_symbolic(sym, Tv, Ti)
            sym.p = C_NULL
        end
    end
end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, num::Symbolic) = num.p

_isnull(x::Union{Symbolic, Numeric}) = x.p == C_NULL
_isnotnull(x::Union{Symbolic, Numeric}) = x.p != C_NULL
"""
    UMFPACK.UmfpackWS(F::UmfpackLU)

Scratch space for `ldiv!(x, F, b; workspace)`, which makes repeated solves allocation-free.
`SparseArrays.sparse_workspace(F)` returns one, as for any sparse factorization.
Without it, `ldiv!` allocates its scratch space on each call. A workspace grows as needed,
so it can be reused with any `UmfpackLU` of the same index type, but not by two calls at
once. It must not share memory with `x`, `b` or `F`.

A solve leaves UMFPACK's statistics of it, such as the number of refinement steps taken, in
`workspace.info`, which `UMFPACK.show_umf_info(F, workspace)` prints. They are those of the
last system solved: the last column of a matrix right-hand side, and the imaginary part of
a complex right-hand side with a real `F`.
"""
struct UmfpackWS{T<:UMFITypes}
    Wi::Vector{T}
    W::Vector{Float64}
    info::Vector{Float64}
    # a column of the right-hand side of a solve in place, which UMFPACK cannot do: a
    # `Float64`, or the real and imaginary parts of a `ComplexF64`, one after the other
    rhs::Vector{Float64}
end

UmfpackWS{T}(Wi::Vector{T}, W::Vector{Float64}, info::Vector{Float64}) where {T<:UMFITypes} =
    UmfpackWS{T}(Wi, W, info, Float64[])
UmfpackWS(Wi::Vector{T}, W::Vector{Float64}, info::Vector{Float64}) where {T<:UMFITypes} =
    UmfpackWS{T}(Wi, W, info)
# UMFPACK marks an entry of `info` that it has not set with -1
UmfpackWS{T}(Wi::Vector{T}, W::Vector{Float64}) where {T<:UMFITypes} =
    UmfpackWS{T}(Wi, W, fill(-1.0, UMFPACK_INFO))
UmfpackWS(Wi::Vector{T}, W::Vector{Float64}) where {T<:UMFITypes} = UmfpackWS{T}(Wi, W)
# the arrays the workspace is stored in, for the aliasing checks; `rhs` is not handed out
LinearAlgebra.aliasparts(ws::UmfpackWS) = (ws.Wi, ws.W, ws.info)
# the column of the right-hand side, which grows to `n` entries of `T`
_rhscolumn(ws::UmfpackWS, ::Type{Float64}, n) = resize!(ws.rhs, n)
_rhscolumn(ws::UmfpackWS, ::Type{ComplexF64}, n) = reinterpret(ComplexF64, resize!(ws.rhs, 2n))

UmfpackWS{T}(Wisize::Integer, Wsize::Integer) where {T<:UMFITypes} =
    UmfpackWS{T}(Vector{T}(undef, Wisize), Vector{Float64}(undef, Wsize))

UmfpackWS(S::AbstractSparseMatrixCSC{Tv,Ti}, refinement::Bool) where {Tv,Ti} = UmfpackWS{Ti}(
    Vector{Ti}(undef, size(S, 2)),
    Vector{Float64}(undef, workspace_W_size(S, refinement)))

function Base.resize!(W::UmfpackWS, S, refinement::Bool; expand_only=false)
    (!expand_only || length(W.Wi) < size(S, 2)) && resize!(W.Wi, size(S, 2))
    ws = workspace_W_size(S, refinement)
    (!expand_only || length(W.W) < ws) && resize!(W.W, ws)
    return W
end

Base.similar(w::UmfpackWS) = UmfpackWS(similar(w.Wi), similar(w.W))

## Should this type be immutable?
"""
    UMFPACK.UmfpackLU{Tv,Ti} <: SparseArrays.SparseFactorization{Tv,Ti}

The LU factorization of a sparse matrix computed by UMFPACK, returned by
[`lu`](@ref UMFPACK.lu). `Tv` is `Float64` or `ComplexF64`, and `Ti` is
`Int32` or `Int64` (only `Int32` on 32-bit systems). `F` holds a zero-based copy of the
factorized matrix together with UMFPACK's opaque symbolic and numeric objects, which are
released by finalizers.

The factors are copied out of UMFPACK on each property access:

| Property | Description                                   |
|:---------|:----------------------------------------------|
| `F.L`    | unit lower triangular `SparseMatrixCSC`       |
| `F.U`    | upper triangular `SparseMatrixCSC`            |
| `F.p`    | row permutation `Vector`                      |
| `F.q`    | column permutation `Vector`                   |
| `F.Rs`   | `Vector` of row scaling factors               |
| `F.:(:)` | the tuple `(L, U, p, q, Rs)`, extracted in one call |

They satisfy `F.L * F.U == (F.Rs .* A)[F.p, F.q]`.

`F` supports `\\`, `ldiv!`, [`det`](@ref), `logabsdet`, [`issuccess`](@ref), `nnz`,
`adjoint`, `transpose`, [`UMFPACK.rcond`](@ref SuiteSparse.UMFPACK.rcond) and
refactorization with `lu!`. A serialized `UmfpackLU` carries the matrix rather than the
factors, which are recomputed on first use after deserialization.

`ldiv!` takes an optional [`UMFPACK.UmfpackWS`](@ref SuiteSparse.UMFPACK.UmfpackWS), which
`SparseArrays.sparse_workspace(F)` returns, to avoid allocating. Solves (`\\` or `ldiv!`,
with `F`, `F'` or `transpose(F)`), `det`,
`logabsdet` and the factor properties only read `F` and take no lock, so several tasks can
use one `F` at the same time, provided that none of them refactorizes it with `lu!`
meanwhile; a task that does needs its own `copy(F)`, which is independent of `F` and
duplicates the factors. `lu!` and `copy` take an internal lock.

# Examples
```jldoctest
julia> A = sparse([4.0 1.0 0.0; 1.0 4.0 1.0; 0.0 1.0 4.0]);

julia> F = lu(A);

julia> F.L * F.U ≈ (F.Rs .* A)[F.p, F.q]
true

julia> L, U, p, q, Rs = F.:(:);

julia> L * U ≈ (Rs .* A)[p, q]
true
```
"""
mutable struct UmfpackLU{Tv<:UMFVTypes,Ti<:UMFITypes} <: SparseFactorization{Tv,Ti}
    symbolic::Symbolic{Tv, Ti}
    numeric::Numeric{Tv, Ti}
    m::Int
    n::Int
    colptr::Vector{Ti}                  # 0-based column pointers
    rowval::Vector{Ti}                  # 0-based row indices
    nzval::Vector{Tv}
    status::Int
    control::Vector{Float64}
    info::Vector{Float64}
    lock::ReentrantLock
end

function UmfpackLU(S::AbstractSparseMatrixCSC{Tv, Ti};
    control=get_umfpack_control(Tv, Ti)) where
    {Tv<:UMFVTypes,Ti<:UMFITypes}

    zerobased = getcolptr(S)[1] == 0
    return UmfpackLU(Symbolic{Tv, Ti}(C_NULL), Numeric{Tv, Ti}(C_NULL),
                    size(S, 1), size(S, 2),
                    zerobased ? copy(getcolptr(S)) : decrement(getcolptr(S)),
                    zerobased ? copy(getrowval(S)) : decrement(getrowval(S)),
                    copy(getnzval(S)), 0,
                    Vector{Float64}(_checkcontrol(control)), Vector{Float64}(undef, UMFPACK_INFO),
                    ReentrantLock()
    )
end
# UMFPACK reads `UMFPACK_CONTROL` settings from the vector it is passed, whatever its length,
# so a shorter `control` is refused here, before any C call. Its values are converted to
# `Float64`.
function _checkcontrol(control)
    control isa AbstractVector{<:Real} && length(control) >= UMFPACK_CONTROL && return control
    throw(ArgumentError(lazy"`UMFPACKSolver` takes as the `control` of `lu` a vector of `UMFPACK_CONTROL` = $UMFPACK_CONTROL real values, as `UMFPACK.get_umfpack_control(Tv, Ti)` returns; got $(summary(control))"))
end

workspace_W_size(S::Union{UmfpackLU{<:AbstractFloat}, AbstractSparseMatrixCSC{<:AbstractFloat}}, refinement::Bool) = refinement ? 5 * size(S, 2) : size(S, 2)
workspace_W_size(S::Union{UmfpackLU{<:Complex}, AbstractSparseMatrixCSC{<:Complex}}, refinement::Bool) = refinement ? 10 * size(S, 2) : 4 * size(S, 2)

const UMFAdjOrTransLU = Union{TransposeFactorization{<:Any, <:UmfpackLU}, AdjointFactorization{<:Any, <:UmfpackLU}}
has_refinement(F::UMFAdjOrTransLU) = has_refinement(parent(F))
has_refinement(F::UmfpackLU) = has_refinement(F.control)
has_refinement(control::AbstractVector) = control[JL_UMFPACK_IRSTEP] > 0

UmfpackWS(F::UmfpackLU{Tv, Ti}, refinement::Bool=has_refinement(F)) where {Tv, Ti} = UmfpackWS(
        Vector{Ti}(undef, size(F, 2)),
        Vector{Float64}(undef, workspace_W_size(F, refinement)))
UmfpackWS(F::UMFAdjOrTransLU, refinement::Bool=has_refinement(F)) = UmfpackWS(parent(F), refinement)
sparse_workspace(F::UmfpackLU) = UmfpackWS(F)

"""
    copy(F::UmfpackLU)::UmfpackLU

Return an independent copy of `F`, with its own matrix, symbolic and numeric factors,
`control`, `info` and lock; refactorizing either one with [`lu!`](@ref) does not affect
the other. `deepcopy(F)` does the same.
"""
Base.copy(F::UmfpackLU) = @lock F.lock UmfpackLU(
        umfpack_copy_symbolic(F.symbolic),
        umfpack_copy_numeric(F.numeric),
        F.m, F.n,
        copy(F.colptr),
        copy(F.rowval),
        copy(F.nzval),
        F.status,
        copy(F.control),
        copy(F.info),
        ReentrantLock()
    )
# The workspace argument is accepted for compatibility; solves take their workspace from
# `ldiv!`.
Base.copy(F::UmfpackLU, ::UmfpackWS) = copy(F)
# the arrays the factorization is stored in, for LinearAlgebra's aliasing checks
LinearAlgebra.aliasparts(F::UmfpackLU) = (getfield(F, :colptr), getfield(F, :rowval),
    getfield(F, :nzval), getfield(F, :control), getfield(F, :info))
Base.copy(F::T, ::UmfpackWS) where {T <: UMFAdjOrTransLU} = T(copy(parent(F)))

# The default deepcopy would duplicate the raw symbolic and numeric pointers into
# wrappers without finalizers, leaving them dangling once the original is freed.
function Base.deepcopy_internal(F::UmfpackLU, stackdict::IdDict)
    haskey(stackdict, F) && return stackdict[F]::typeof(F)
    G = copy(F)
    stackdict[F] = G
    return G
end

show_umf_ctrl(F::UmfpackLU, level::Real=2.0) =
    @lock F.lock show_umf_ctrl(F.control, level)


show_umf_info(F::UmfpackLU, level::Real=2.0) =
    @lock F.lock show_umf_info(F.control, F.info, level)
show_umf_info(F::UmfpackLU, workspace::UmfpackWS, level::Real=2.0) =
    @lock F.lock show_umf_info(F.control, workspace.info, level)


"""
    UMFPACK.UMFPACKSolver()

The solver that computes `lu` of a sparse matrix with UMFPACK, and returns an
[`UMFPACK.UmfpackLU`](@ref SuiteSparse.UMFPACK.UmfpackLU). It takes a matrix of `Float64`,
`Float32`, `Float16`, machine integers or rationals of them, real or complex, which it
factorizes in `Float64` or `ComplexF64`, with the index types of `UmfpackLU`. It is the
default solver of `lu` for these matrices; pass it as
`lu(A; alg = SuiteSparse.UMFPACK.UMFPACKSolver())`, or name it in a project's preference
as `"SuiteSparse.UMFPACK.UMFPACKSolver"`. Its keywords are those of
[`lu`](@ref UMFPACK.lu) and [`lu!`](@ref UMFPACK.lu!). As the `ordering` of `lu` it takes
`:auto`, `:amd`, `:colamd` and `:natural`, and `SuiteSparse.AMDOrdering()` and
`SuiteSparse.COLAMDOrdering()` as `:amd` and `:colamd`.

!!! warning "Experimental"
    The interface for solvers is new in Julia 1.15 and may still change.
"""
struct UMFPACKSolver <: SparseSolver end

"""
    lu(A::AbstractSparseMatrixCSC; check = true, allowsingular = false, q = nothing, ordering = :auto, control = UMFPACK.get_umfpack_control(Tv, Ti)) -> F::UmfpackLU

Compute the LU factorization of a sparse matrix `A`.

For sparse `A` with real or complex element type, the return type of `F` is
`UmfpackLU{Tv, Ti}`, with `Tv` = [`Float64`](@ref) or `ComplexF64` respectively and
`Ti` is an integer type ([`Int32`](@ref) or [`Int64`](@ref)).

When `check = true`, an error is thrown if the decomposition fails.
When `check = false`, responsibility for checking the decomposition's
validity (via [`issuccess`](@ref)) lies with the user.

By default, as for dense `lu`, a singular matrix is a failure. With `allowsingular = true`
it is a success: `check = true` does not throw for it, and `issuccess(F; allowsingular = true)`
is `true`. `F.U` then has zeros on its diagonal, `det(F)` is zero, and `F \\ b` throws a
`SingularException`.

`q` is the initial ordering of the columns: a permutation vector, one-based or zero-based,
or `nothing` for UMFPACK's own. UMFPACK may refine the order it is given, so `F.q` can
differ from `q`.

`ordering` names the way UMFPACK finds its own order of the columns:

- `:auto`, the default, is UMFPACK's choice between its two strategies, by the symmetry of
  the pattern of `A` and the entries on its diagonal, with the ordering of the strategy.
- `:amd` is the symmetric strategy: the approximate minimum degree ordering AMD of the
  pattern of `A + Aᵀ`, with the pivots taken from the diagonal where they are large enough.
  UMFPACK takes the unsymmetric strategy for a matrix that it finds unfit for this one,
  such as a rectangular matrix.
- `:colamd` is the unsymmetric strategy: the column ordering COLAMD of `A`, which UMFPACK
  refines during the factorization, with partial pivoting that does not prefer the
  diagonal.
- `:natural` is no fill-reducing ordering, in the strategy that UMFPACK chooses, and no
  refinement: the columns keep their order. UMFPACK still pivots on the rows, and still
  moves the singletons to the front, the pivots that it finds to need no elimination,
  unless `control[UMFPACK.JL_UMFPACK_SINGLETONS]` is zero. So `F.q` is `1:size(A, 2)` for a
  matrix without singletons that has a pivot in every column, and `F.p` need not be
  `1:size(A, 1)`.

`SuiteSparse.AMDOrdering()` and `SuiteSparse.COLAMDOrdering()` are taken as `:amd` and
`:colamd`. An `ordering` other than `:auto` sets the ordering and whether the order is
fixed, and `:amd` and `:colamd` the strategy too, in the `control` of the factorization,
over what a given `control` says; that is a copy of the one given, so that [`lu!`](@ref)
keeps it. Any other value throws an `ArgumentError`, and so does an `ordering` other than
`:auto` together with `q`.

Any other keyword throws an `ArgumentError`.

The `control` vector defaults to this package's configuration of UMFPACK, which differs from
UMFPACK's defaults in that iterative refinement is off. It can be changed by passing a vector
of `UMFPACK_CONTROL` (20) values, see the UMFPACK manual for possible
configurations; a shorter `control` throws an `ArgumentError`.
For example to reenable iterative refinement:

```julia
control = SuiteSparse.UMFPACK.get_umfpack_control(Float64, Int64)  # the defaults for a Float64 matrix
control[SuiteSparse.UMFPACK.JL_UMFPACK_IRSTEP] = 2.0  # UMFPACK's default number of refinement steps
F = lu(A; control)
x = F \\ b   # solves with iterative refinement
```

The individual components of the factorization `F` are its properties, such as `F.L`:

| Component | Description                         |
|:----------|:------------------------------------|
| `L`       | `L` (lower triangular) part of `LU` |
| `U`       | `U` (upper triangular) part of `LU` |
| `p`       | row permutation `Vector`            |
| `q`       | column permutation `Vector`         |
| `Rs`      | `Vector` of scaling factors         |
| `:`       | `(L,U,p,q,Rs)` components           |

The relation between `F` and `A` is

`F.L*F.U == (F.Rs .* A)[F.p, F.q]`

`F` further supports the following functions:

- [`\\`](@ref)
- [`det`](@ref)
- `ldiv!`

`ldiv!(x, F, b)` allocates scratch space on each call. To solve repeatedly without
allocating, create a [`UMFPACK.UmfpackWS`](@ref SuiteSparse.UMFPACK.UmfpackWS) once and
pass it as `ldiv!(x, F, b; workspace)`. A workspace can be reused, but not by two calls at
once.

See also [`lu!`](@ref)

# Examples
```jldoctest
julia> A = sparse([2.0 1 0; 0 3 1; 1 0 4]); b = [1.0, 2.0, 3.0];

julia> F = lu(A);

julia> F \\ b ≈ A \\ b
true

julia> F.L * F.U ≈ (F.Rs .* A)[F.p, F.q]
true
```

!!! note
    `lu(A::AbstractSparseMatrixCSC)` uses the UMFPACK[^ACM832] library that is part of
    [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse).
    As this library only supports sparse matrices with [`Float64`](@ref) or
    `ComplexF64` elements, `lu` converts a matrix of `Float16`, `Float32`, machine integers
    or rationals of them into a copy that is of type `SparseMatrixCSC{Float64}` or
    `SparseMatrixCSC{ComplexF64}` as appropriate. Any other matrix, such as one of
    `BigFloat`, dual numbers or fixed-point numbers, or one with an index type other than
    `Int32` or `Int64`, is factorized in Julia by `SparseArrays.GenericSparseLU`. `lu` then
    returns a `SparseArrays.SparseLU` with a fill-reducing ordering from AMD or COLAMD, and
    accepts the keywords of `SparseArrays.sparselu` as well as `check` and `allowsingular`.

[^ACM832]: Davis, Timothy A. (2004b). Algorithm 832: UMFPACK V4.3---an Unsymmetric-Pattern Multifrontal Method. ACM Trans. Math. Softw., 30(2), 196–199. [doi:10.1145/992200.992206](https://doi.org/10.1145/992200.992206)
"""
LinearAlgebra.lu(::AbstractSparseMatrixCSC{Tv,Ti}) where {Tv<:UMFVTypes,Ti<:UMFITypes}
# documents the method of SparseArrays, which calls the one below
function sparse_factorize(f::typeof(lu), alg::UMFPACKSolver, S::SparseMatrixCSC{Tv,Ti}; check::Bool = true,
                          allowsingular::Bool = false, q = nothing, control = get_umfpack_control(Tv, Ti),
                          ordering = :auto, kws...) where {Tv<:UMFVTypes,Ti<:UMFITypes}
    isempty(kws) || throw_solver_keywords(f, alg, kws, (:check, :allowsingular, :q, :control, :ordering))
    ordering = _checkordering(f, ordering, q)
    res = UmfpackLU(S; control)
    _setordering!(res.control, ordering)
    umfpack_numeric!(res; q)
    check && _checksuccess(res, allowsingular)
    return res
end
# The keyword `ordering` of `f`, which is `lu` or `lu!`, is one of the symbols that the solvers
# of SparseArrays share, which this returns, or this package's own ordering that one of them
# names, and is not given together with `q`, which is the order itself.
function _checkordering(f, ordering, q)
    name = _ordering_symbol(ordering)
    name === :auto && return :auto
    (name === :amd || name === :colamd || name === :natural) ||
        _throw_ordering("UMFPACKSolver", f, "`:auto`, `:amd`, `:colamd` or `:natural`", ordering)
    q === nothing || _throw_order_and_ordering(:q)
    return name
end
# Write the settings that `ordering` stands for to the `control` of a factorization, which is
# its own copy; `:auto` leaves them as they are. UMFPACK orders with AMD in its symmetric
# strategy only and with COLAMD in its unsymmetric one only, so that `:amd` and `:colamd`
# each name the strategy, and the strategy chooses the pivots too. Without an ordering
# UMFPACK still reorders the columns within each of its frontal matrices during the
# factorization, in the unsymmetric strategy, unless told that their order is fixed. Whether
# it is fixed is the strategy's to say for `:amd` and `:colamd`, which is UMFPACK's default:
# a `control` that fixes the order would keep COLAMD's order from being refined.
function _setordering!(control::Vector{Float64}, ordering::Symbol)
    if ordering === :amd
        control[JL_UMFPACK_STRATEGY] = UMFPACK_STRATEGY_SYMMETRIC
        control[JL_UMFPACK_ORDERING] = UMFPACK_ORDERING_AMD
        control[JL_UMFPACK_FIXQ] = UMFPACK_DEFAULT_FIXQ
    elseif ordering === :colamd
        control[JL_UMFPACK_STRATEGY] = UMFPACK_STRATEGY_UNSYMMETRIC
        control[JL_UMFPACK_ORDERING] = UMFPACK_ORDERING_AMD
        control[JL_UMFPACK_FIXQ] = UMFPACK_DEFAULT_FIXQ
    elseif ordering === :natural
        control[JL_UMFPACK_ORDERING] = UMFPACK_ORDERING_NONE
        control[JL_UMFPACK_FIXQ] = 1
    end
    return control
end

# UMFPACK works in double precision, and takes the narrower floats, the integers and the
# rationals that `float` makes a `Float64`
const UMFConvertTypes = Union{Bool, Base.BitInteger, Rational{<:Base.BitInteger}}
const UMFRealTypes = Union{Float64,Float32,Float16,UMFConvertTypes}
sparse_matrixtype(::typeof(lu), ::UMFPACKSolver,
    ::Type{<:SparseMatrixCSC{<:UMFRealTypes,Ti}}) where {Ti<:UMFITypes} = SparseMatrixCSC{Float64,Ti}
sparse_matrixtype(::typeof(lu), ::UMFPACKSolver,
    ::Type{<:SparseMatrixCSC{<:Complex{<:UMFRealTypes},Ti}}) where {Ti<:UMFITypes} = SparseMatrixCSC{ComplexF64,Ti}
sparse_solver_default(::typeof(lu),
    ::Type{<:SparseMatrixCSC{<:Union{UMFRealTypes,Complex{<:UMFRealTypes}},<:UMFITypes}}) = UMFPACKSolver()

"""
    lu!(F::UmfpackLU, A::AbstractSparseMatrixCSC; check=true, allowsingular=false, reuse_symbolic=true, q=nothing, ordering=:auto) -> F::UmfpackLU

Compute the LU factorization of a sparse matrix `A`, reusing the symbolic
factorization of an already existing LU factorization stored in `F`.
Unless `reuse_symbolic` is set to false, the sparse matrix `A` must have an
identical nonzero pattern as the matrix used to create the LU factorization `F`,
otherwise an error is thrown. If the size of `A` and `F` differ, all vectors are
resized accordingly and the symbolic factorization is computed anew.

When `check = true`, an error is thrown if the decomposition fails.
When `check = false`, responsibility for checking the decomposition's
validity (via [`issuccess`](@ref)) lies with the user. With `allowsingular = true`, a singular
matrix is a success, as for [`lu`](@ref).

`q` is the initial ordering of the columns, as for [`lu`](@ref). A given `q` computes the
symbolic factorization anew, whatever `reuse_symbolic` is.

`ordering` is as for [`lu`](@ref), except for `:auto`, the default, which keeps the ordering
of `F`: a symbolic factorization computed anew takes the ordering in `F.control`, where the
`lu` or `lu!` that last named one wrote it. Any other `ordering` computes the symbolic
factorization anew with it, whatever `reuse_symbolic` is, and writes its settings to
`F.control` as `lu` writes them to a `control` that it is given, so that the next `lu!` keeps
it. Together with `q` it throws an `ArgumentError`, and so does any other keyword.

See also [`lu`](@ref)

!!! note
    `lu!(F::UmfpackLU, A::AbstractSparseMatrixCSC)` uses the UMFPACK library that is part of
    SuiteSparse. As this library only supports sparse matrices with [`Float64`](@ref) or
    `ComplexF64` elements, `lu!` converts `A` to the element type of `F`. A complex `A`
    cannot refactorize a real `F`, and throws an `ArgumentError`.

!!! compat "Julia 1.5"
    `lu!` for `UmfpackLU` requires at least Julia 1.5.

# Examples
```jldoctest
julia> A = sparse(Float64[1.0 2.0; 0.0 3.0]);

julia> F = lu(A);

julia> B = sparse(Float64[1.0 1.0; 0.0 1.0]);

julia> lu!(F, B);

julia> F \\ ones(2)
2-element Vector{Float64}:
 0.0
 1.0
```
"""
LinearAlgebra.lu!(::UmfpackLU, ::AbstractSparseMatrixCSC)
# documents the method of SparseArrays, which calls the one below
function sparse_refactorize!(::typeof(lu), F::UmfpackLU{Tv, Ti}, S::AbstractSparseMatrixCSC;
  check::Bool=true, allowsingular::Bool=false, reuse_symbolic::Bool=true, q=nothing, ordering=:auto, kws...) where {Tv, Ti}
    isempty(kws) || throw_solver_keywords(lu!, UMFPACKSolver(), kws, (:check, :allowsingular, :reuse_symbolic, :q, :ordering))
    ordering = _checkordering(lu!, ordering, q)
    zerobased = getcolptr(S)[1] == 0
    if max(size(S)..., length(getnzval(S))) >= typemax(Ti)
        throw(ArgumentError(lazy"matrix of size $(size(S)) with $(length(getnzval(S))) stored entries does not fit the $Ti indices of $(typeof(F)); use lu(S) instead"))
    end
    if Tv <: Real && !(eltype(S) <: Real)
        throw(ArgumentError(lazy"cannot refactorize the real $(typeof(F)) with a matrix of eltype $(eltype(S)); use lu(S) instead"))
    end
    _checkconvertible(Tv, getnzval(S))

    @lock F.lock begin
        # an ordering other than that of `F` is one for the symbolic factorization to take
        if ordering !== :auto
            _setordering!(F.control, ordering)
            reuse_symbolic = false
        end
        # the symbolic factors are those of a matrix of another size
        reuse_symbolic && _isnotnull(F.symbolic) && size(S) != (F.m, F.n) && (reuse_symbolic = false)

        F.m = size(S, 1)
        F.n = size(S, 2)

        resize!(F.colptr, length(getcolptr(S)))
        if zerobased
            F.colptr .= getcolptr(S)
        else
            F.colptr .= getcolptr(S) .- one(Ti)
        end

        resize!(F.rowval, length(getrowval(S)))
        if zerobased
            F.rowval .= getrowval(S)
        else
            F.rowval .= getrowval(S) .- one(Ti)
        end

        resize!(F.nzval, length(getnzval(S)))
        F.nzval .= getnzval(S)

        lu!(F; reuse_symbolic, check, allowsingular, q)
    end
    return F
end

function lu!(F::UmfpackLU{Tv, Ti}; check::Bool=true, allowsingular::Bool=false, reuse_symbolic::Bool=true,
  q=nothing) where {Tv, Ti}
    @lock F.lock begin
        # the permutation is used only by the symbolic factorization
        q === nothing || (reuse_symbolic = false)
        if !reuse_symbolic && _isnotnull(F.symbolic)
            umfpack_free_symbolic(F.symbolic, Tv, Ti)
            F.symbolic = Symbolic{Tv, Ti}(C_NULL)
        end
        umfpack_numeric!(F; reuse_numeric = false, q)
        check && _checksuccess(F, allowsingular)
    end
    return F
end

# The factors are copied out of the C numeric object, which those calls only read.
# Inference propagates a constant name into `getproperty` unasked, but into
# `_factor_property` only when told to.
@inline function getproperty(lu::UmfpackLU, d::Symbol)
    if d === :L || d === :U || d === :p || d === :q || d === :Rs || d === :(:)
        return _factor_property(lu, d)
    else
        return getfield(lu, d)
    end
end

size(F::UmfpackLU) = (F.m, F.n)
function size(F::UmfpackLU, dim::Integer)
    if dim < 1
        throw(ArgumentError("size: dimension $dim out of range"))
    elseif dim == 1
        return Int(F.m)
    elseif dim == 2
        return Int(F.n)
    else
        return 1
    end
end

function show(io::IO, mime::MIME{Symbol("text/plain")}, F::UmfpackLU)
    if !issuccess(F)
        print(io, "Failed factorization of type $(typeof(F))")
    elseif _isnull(F.numeric)
        summary(io, F)
        print(io, "\nfactors not computed yet; they are computed on first use")
    else
        summary(io, F); println(io)
        println(io, "L factor:")
        show(io, mime, F.L)
        println(io, "\nU factor:")
        show(io, mime, F.U)
    end
end

function serialize(s::AbstractSerializer, L::UmfpackLU{Tv, Ti}) where {Tv, Ti}
    # TODO: If we can get a C FILE handle we can serialize umfpack_numeric and
    # umfpack_symbolic. using the save_{numeric | symbolic} functions.
    Serialization.serialize_type(s, typeof(L))
    serialize(s, L.m)
    serialize(s, L.n)
    serialize(s, L.colptr)
    serialize(s, L.rowval)
    serialize(s, L.nzval)
    serialize(s, L.control)
    serialize(s, L.info)
    serialize(s, L.status)
end
function deserialize(s::AbstractSerializer, ::Type{UmfpackLU{Tv,Ti}}) where {Tv,Ti}
    # TODO: If we can get a C FILE handle we can deserialize umfpack_numeric and
    # umfpack_symbolic. using the load_{numeric | symbolic} functions.
    m        = deserialize(s)
    n        = deserialize(s)
    colptr   = deserialize(s)
    rowval   = deserialize(s)
    nzval    = deserialize(s)
    control  = deserialize(s)
    info     = deserialize(s)
    status   = deserialize(s)
    return UmfpackLU{Tv,Ti}(Symbolic{Tv, Ti}(C_NULL), Numeric{Tv, Ti}(C_NULL),
        m, n, colptr, rowval, nzval, status,
        control, info, ReentrantLock())
end

function _zerobased_perm(::Type{Ti}, q::AbstractVector{<:Integer}, n::Integer) where {Ti}
    length(q) == n ||
        throw(DimensionMismatch("permutation q has length $(length(q)), but the matrix has $n columns"))
    return !isempty(q) && minimum(q) == 1 ? Vector{Ti}(q) .- one(Ti) : convert(Vector{Ti}, q)
end

# compute the sign/parity of a permutation
function _signperm(p)
    n = length(p)
    result = 0
    todo = trues(n)
    while any(todo)
        k = findfirst(todo)
        todo[k] = false
        result += 1 # increment element count
        j = p[k]
        while j != k
            result += 1 # increment element count
            todo[j] = false
            j = p[j]
        end
        result += 1 # increment cycle count
    end
    return ifelse(isodd(result), -1, 1)
end

# UMFPACK reports whether its scale factors multiply (`do_recip`) or divide the rows of A;
# `F.Rs` always multiplies.
_scale_factors!(Rs, do_recip) = do_recip == 0 ? map!(inv, Rs, Rs) : Rs

# A call that only reads the factorization takes no lock. That covers the solves, whose
# scratch space and `info` belong to the workspace of the call, and `det`, `logabsdet` and
# the factor properties, which pass UMFPACK no `info`. The numeric factors are missing
# only in a deserialized or hand-built `UmfpackLU`, and computing them is a write, done
# under the lock.
_ensure_numeric!(lu::UmfpackLU) = _isnull(lu.numeric) ? umfpack_numeric!(lu) : lu

# UMFPACK needs contiguous vectors; solve through contiguous copies otherwise.
function _unit_stride_solve!(x, lu, b, typ, workspace::UmfpackWS)
    xc = stride(x, 1) == 1 ? x : similar(x, length(x))
    bc = stride(b, 1) == 1 ? b : collect(b)
    solve!(xc, lu, bc, typ; workspace)
    xc === x || copyto!(x, xc)
    return x
end

## Wrappers for UMFPACK functions

# generate the name of the C function according to the value and integer types
umf_nm(nm,Tv,Ti) = "umfpack_" * (Tv === :Float64 ? "d" : "z") * (Ti === :Int64 ? "l_" : "i_") * nm

for itype in UmfpackIndexTypes
    sym_r = Symbol(umf_nm("symbolic", :Float64, itype))
    symq_r = Symbol(umf_nm("qsymbolic", :Float64, itype))
    sym_c = Symbol(umf_nm("symbolic", :ComplexF64, itype))
    symq_c = Symbol(umf_nm("qsymbolic", :ComplexF64, itype))
    num_r = Symbol(umf_nm("numeric", :Float64, itype))
    num_c = Symbol(umf_nm("numeric", :ComplexF64, itype))
    sol_r = Symbol(umf_nm("solve", :Float64, itype))
    sol_c = Symbol(umf_nm("solve", :ComplexF64, itype))
    wsol_r = Symbol(umf_nm("wsolve", :Float64, itype))
    wsol_c = Symbol(umf_nm("wsolve", :ComplexF64, itype))
    det_r = Symbol(umf_nm("get_determinant", :Float64, itype))
    det_z = Symbol(umf_nm("get_determinant", :ComplexF64, itype))
    lunz_r = Symbol(umf_nm("get_lunz", :Float64, itype))
    lunz_z = Symbol(umf_nm("get_lunz", :ComplexF64, itype))
    get_num_r = Symbol(umf_nm("get_numeric", :Float64, itype))
    get_num_z = Symbol(umf_nm("get_numeric", :ComplexF64, itype))
    @eval begin
        function umfpack_symbolic!(U::UmfpackLU{Float64,$itype}, q::Union{Nothing, AbstractVector{<:Integer}})
            @lock U.lock begin
                _isnotnull(U.symbolic) && return U
                LibSuiteSparse.init_suitesparse()
                tmp = Ref{Ptr{Cvoid}}(C_NULL)
                if q === nothing
                    @isok $sym_r(U.m, U.n, U.colptr, U.rowval, U.nzval, tmp, U.control, U.info)
                else
                    qq = _zerobased_perm($itype, q, U.n)
                    @isok $symq_r(U.m, U.n, U.colptr, U.rowval, U.nzval, qq, tmp, U.control, U.info)
                end
                U.symbolic = Symbolic{Float64, $itype}(tmp[])

            end
            return U
        end
        function umfpack_symbolic!(U::UmfpackLU{ComplexF64,$itype}, q::Union{Nothing, AbstractVector{<:Integer}})
            @lock U.lock begin
                _isnotnull(U.symbolic) && return U
                LibSuiteSparse.init_suitesparse()
                tmp = Ref{Ptr{Cvoid}}(C_NULL)
                if q === nothing
                    @isok $sym_c(U.m, U.n, U.colptr, U.rowval, real(U.nzval), imag(U.nzval), tmp,
                                 U.control, U.info)
                else
                    qq = _zerobased_perm($itype, q, U.n)
                    @isok $symq_c(U.m, U.n, U.colptr, U.rowval, real(U.nzval), imag(U.nzval), qq, tmp, U.control, U.info)
                end
                U.symbolic = Symbolic{ComplexF64, $itype}(tmp[])
            end
            return U
        end
        function umfpack_numeric!(U::UmfpackLU{Float64,$itype}; reuse_numeric=true, q=nothing)
            @lock U.lock begin
                (reuse_numeric && _isnotnull(U.numeric)) && return U
                LibSuiteSparse.init_suitesparse()
                # Free the previous factorization eagerly and drop
                # it before the symbolic and numeric calls, so that a failure
                # in either does not leave a stale numeric object behind.
                umfpack_free_numeric(U.numeric, Float64, $itype)
                U.numeric = Numeric{Float64, $itype}(C_NULL)
                U.status = UMFPACK_ERROR_invalid_Numeric_object
                _isnull(U.symbolic) && umfpack_symbolic!(U, q)
                tmp = Ref{Ptr{Cvoid}}(C_NULL)
                status = $num_r(U.colptr, U.rowval, U.nzval, U.symbolic, tmp, U.control, U.info)
                U.status = status
                U.numeric = Numeric{Float64, $itype}(tmp[])
                if status != UMFPACK_WARNING_singular_matrix
                    umferror(status)
                end
            end
            return U
        end
        function umfpack_numeric!(U::UmfpackLU{ComplexF64,$itype}; reuse_numeric=true, q=nothing)
            @lock U.lock begin
                (reuse_numeric && _isnotnull(U.numeric)) && return U
                LibSuiteSparse.init_suitesparse()
                umfpack_free_numeric(U.numeric, ComplexF64, $itype)
                U.numeric = Numeric{ComplexF64, $itype}(C_NULL)
                U.status = UMFPACK_ERROR_invalid_Numeric_object
                _isnull(U.symbolic) && umfpack_symbolic!(U, q)
                tmp = Ref{Ptr{Cvoid}}(C_NULL)
                status = $num_c(U.colptr, U.rowval, real(U.nzval), imag(U.nzval), U.symbolic, tmp,
                    U.control, U.info)
                U.status = status
                U.numeric = Numeric{ComplexF64, $itype}(tmp[])
                if status != UMFPACK_WARNING_singular_matrix
                    umferror(status)
                end
            end
            return U
        end
        function solve!(x::StridedVector{Float64},
            lu::UmfpackLU{Float64,$itype}, b::StridedVector{Float64},
            typ::Integer; workspace::Union{Nothing,UmfpackWS{$itype}} = nothing)
            Base.mightalias(x, b) && (b = copy(b))
            workspace === nothing && (workspace = UmfpackWS(lu))
            if stride(x, 1) != 1 || stride(b, 1) != 1
                return _unit_stride_solve!(x, lu, b, typ, workspace)
            end
            resize!(workspace, lu, has_refinement(lu); expand_only = true)
            _ensure_numeric!(lu)
            (size(b, 1) == lu.m) && (size(b) == size(x)) || throw(DimensionMismatch())
            @isok $wsol_r(typ, lu.colptr, lu.rowval, lu.nzval,
                x, b, lu.numeric, lu.control,
                workspace.info, workspace.Wi, workspace.W)
            return x
        end
        function solve!(x::StridedVector{ComplexF64},
            lu::UmfpackLU{ComplexF64,$itype}, b::StridedVector{ComplexF64},
            typ::Integer; workspace::Union{Nothing,UmfpackWS{$itype}} = nothing)
            Base.mightalias(x, b) && (b = copy(b))
            workspace === nothing && (workspace = UmfpackWS(lu))
            if stride(x, 1) != 1 || stride(b, 1) != 1
                return _unit_stride_solve!(x, lu, b, typ, workspace)
            end
            resize!(workspace, lu, has_refinement(lu); expand_only = true)
            _ensure_numeric!(lu)
            (size(b, 1) == lu.m) && (size(b) == size(x)) || throw(DimensionMismatch())
            @isok $wsol_c(typ, lu.colptr, lu.rowval, lu.nzval, C_NULL, x, C_NULL, b,
                C_NULL, lu.numeric, lu.control, workspace.info, workspace.Wi, workspace.W)
            return x
        end
        function sparse_det(lu::UmfpackLU{Float64,$itype})
            checksquare(lu)
            mx = Ref{Float64}(zero(Float64))
            _ensure_numeric!(lu)
            _det_status($det_r(mx, C_NULL, lu.numeric, C_NULL))
            mx[]
        end

        function sparse_det(lu::UmfpackLU{ComplexF64,$itype})
            mx = Ref{Float64}(zero(Float64))
            mz = Ref{Float64}(zero(Float64))
            checksquare(lu)
            _ensure_numeric!(lu)
            _det_status($det_z(mx, mz, C_NULL, lu.numeric, C_NULL))
            complex(mx[], mz[])
        end
        function sparse_logabsdet(F::UmfpackLU{T, $itype}) where {T<:Union{Float64,ComplexF64}} # return log(abs(det)) and sign(det)
            n = checksquare(F)
            _ensure_numeric!(F)
            issuccess(F) || return log(zero(real(T))), zero(T)
            U, Rs, p, q = F.U, F.Rs, F.p, F.q
            s = _signperm(p)*_signperm(q)*one(real(T))
            P = one(T)
            abs_det = zero(real(T))
            # det(A) = prod(diag(U)) / prod(Rs); Rs > 0, and the logs avoid overflow
            @inbounds for i in 1:n
                u_ii = U[i, i]
                P *= sign(u_ii)
                abs_det += log(abs(u_ii)) - log(Rs[i])
            end
            return abs_det, s * P
        end
        function umf_lunz(lu::UmfpackLU{Float64,$itype})
            lnz = Ref{$itype}(zero($itype))
            unz = Ref{$itype}(zero($itype))
            n_row = Ref{$itype}(zero($itype))
            n_col = Ref{$itype}(zero($itype))
            nz_diag = Ref{$itype}(zero($itype))
            _ensure_numeric!(lu)
            @isok $lunz_r(lnz, unz, n_row, n_col, nz_diag, lu.numeric)
            (lnz[], unz[], n_row[], n_col[], nz_diag[])
        end
        function umf_lunz(lu::UmfpackLU{ComplexF64,$itype})
            lnz = Ref{$itype}(zero($itype))
            unz = Ref{$itype}(zero($itype))
            n_row = Ref{$itype}(zero($itype))
            n_col = Ref{$itype}(zero($itype))
            nz_diag = Ref{$itype}(zero($itype))
            _ensure_numeric!(lu)
            @isok $lunz_z(lnz, unz, n_row, n_col, nz_diag, lu.numeric)
            (lnz[], unz[], n_row[], n_col[], nz_diag[])
        end
        Base.@constprop :aggressive function _factor_property(lu::UmfpackLU{Float64, $itype}, d::Symbol)
            if d === :L
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Lp = Vector{$itype}(undef, n_row + 1)
                # L is returned in CSR (compressed sparse row) format
                Lj = Vector{$itype}(undef, lnz)
                Lx = Vector{Float64}(undef, lnz)
                @isok $get_num_r(
                            Lp, Lj, Lx,
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return copy(transpose(SparseMatrixCSC(min(n_row, n_col), n_row,
                                                      increment!(Lp), increment!(Lj), Lx)))
            elseif d === :U
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Up = Vector{$itype}(undef, n_col + 1)
                Ui = Vector{$itype}(undef, unz)
                Ux = Vector{Float64}(undef, unz)
                @isok $get_num_r(
                            C_NULL, C_NULL, C_NULL,
                            Up, Ui, Ux,
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return  SparseMatrixCSC(min(n_row, n_col), n_col, increment!(Up),
                                        increment!(Ui), Ux)
            elseif d === :p
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                P  = Vector{$itype}(undef, n_row)
                @isok $get_num_r(
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL,
                            P, C_NULL, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return increment!(P)
            elseif d === :q
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Q  = Vector{$itype}(undef, n_col)
                @isok $get_num_r(
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, Q, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return increment!(Q)
            elseif d === :Rs
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Rs = Vector{Float64}(undef, n_row)
                do_recip = Ref{$itype}(0)
                @isok $get_num_r(
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL,
                            do_recip, Rs, lu.numeric)
                return _scale_factors!(Rs, do_recip[])
            elseif d === :(:)
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Lp = Vector{$itype}(undef, n_row + 1)
                # L is returned in CSR (compressed sparse row) format
                Lj = Vector{$itype}(undef, lnz)
                Lx = Vector{Float64}(undef, lnz)
                Up = Vector{$itype}(undef, n_col + 1)
                Ui = Vector{$itype}(undef, unz)
                Ux = Vector{Float64}(undef, unz)
                P  = Vector{$itype}(undef, n_row)
                Q  = Vector{$itype}(undef, n_col)
                Rs = Vector{Float64}(undef, n_row)
                do_recip = Ref{$itype}(0)
                @isok $get_num_r(
                            Lp, Lj, Lx,
                            Up, Ui, Ux,
                            P, Q, C_NULL,
                            do_recip, Rs, lu.numeric)
                return (copy(transpose(SparseMatrixCSC(min(n_row, n_col), n_row,
                                                       increment!(Lp), increment!(Lj),
                                                       Lx))),
                        SparseMatrixCSC(min(n_row, n_col), n_col, increment!(Up),
                                        increment!(Ui), Ux),
                        increment!(P), increment!(Q), _scale_factors!(Rs, do_recip[]))
            else
                return getfield(lu, d)
            end
        end
        Base.@constprop :aggressive function _factor_property(lu::UmfpackLU{ComplexF64, $itype}, d::Symbol)
            if d === :L
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Lp = Vector{$itype}(undef, n_row + 1)
                # L is returned in CSR (compressed sparse row) format
                Lj = Vector{$itype}(undef, lnz)
                Lx = Vector{Float64}(undef, lnz)
                Lz = Vector{Float64}(undef, lnz)
                @isok $get_num_z(
                            Lp, Lj, Lx, Lz,
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return copy(transpose(SparseMatrixCSC(min(n_row, n_col), n_row,
                                                      increment!(Lp), increment!(Lj),
                                                      complex.(Lx, Lz))))
            elseif d === :U
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Up = Vector{$itype}(undef, n_col + 1)
                Ui = Vector{$itype}(undef, unz)
                Ux = Vector{Float64}(undef, unz)
                Uz = Vector{Float64}(undef, unz)
                @isok $get_num_z(
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            Up, Ui, Ux, Uz,
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return SparseMatrixCSC(min(n_row, n_col), n_col, increment!(Up),
                                       increment!(Ui), complex.(Ux, Uz))
            elseif d === :p
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                P  = Vector{$itype}(undef, n_row)
                @isok $get_num_z(
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            P, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return increment!(P)
            elseif d === :q
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Q  = Vector{$itype}(undef, n_col)
                @isok $get_num_z(
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, Q, C_NULL, C_NULL,
                            C_NULL, C_NULL, lu.numeric)
                return increment!(Q)
            elseif d === :Rs
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Rs = Vector{Float64}(undef, n_row)
                do_recip = Ref{$itype}(0)
                @isok $get_num_z(
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            C_NULL, C_NULL, C_NULL, C_NULL,
                            do_recip, Rs, lu.numeric)
                return _scale_factors!(Rs, do_recip[])
            elseif d === :(:)
                _ensure_numeric!(lu)
                (lnz, unz, n_row, n_col, nz_diag) = umf_lunz(lu)
                Lp = Vector{$itype}(undef, n_row + 1)
                # L is returned in CSR (compressed sparse row) format
                Lj = Vector{$itype}(undef, lnz)
                Lx = Vector{Float64}(undef, lnz)
                Lz = Vector{Float64}(undef, lnz)
                Up = Vector{$itype}(undef, n_col + 1)
                Ui = Vector{$itype}(undef, unz)
                Ux = Vector{Float64}(undef, unz)
                Uz = Vector{Float64}(undef, unz)
                P  = Vector{$itype}(undef, n_row)
                Q  = Vector{$itype}(undef, n_col)
                Rs = Vector{Float64}(undef, n_row)
                do_recip = Ref{$itype}(0)
                @isok $get_num_z(
                            Lp, Lj, Lx, Lz,
                            Up, Ui, Ux, Uz,
                            P, Q, C_NULL, C_NULL,
                            do_recip, Rs, lu.numeric)
                return (copy(transpose(SparseMatrixCSC(min(n_row, n_col), n_row,
                                                       increment!(Lp), increment!(Lj),
                                                       complex.(Lx, Lz)))),
                        SparseMatrixCSC(min(n_row, n_col), n_col, increment!(Up),
                                        increment!(Ui), complex.(Ux, Uz)),
                        increment!(P), increment!(Q), _scale_factors!(Rs, do_recip[]))
            else
                return getfield(lu, d)
            end
        end
    end
end

# backward compatibility
umfpack_extract(lu::UmfpackLU) = getproperty(lu, :(:))

function Base.propertynames(F::UmfpackLU, private::Bool=false)
    public = (:L, :U, :p, :q, :Rs, :(:))
    private ? ((public ∪ fieldnames(typeof(F)))...,) : public
end

function nnz(lu::UmfpackLU)
    lnz, unz, = umf_lunz(lu)
    return Int(lnz + unz)
end

# with `allowsingular = true`, a singular matrix is a success, as for dense `lu`
LinearAlgebra.issuccess(lu::UmfpackLU; allowsingular::Bool = false) =
    lu.status == UMFPACK_OK || (allowsingular && lu.status == UMFPACK_WARNING_singular_matrix)
_checksuccess(F::UmfpackLU, allowsingular::Bool) =
    issuccess(F; allowsingular) || throw(LinearAlgebra.SingularException(0))

"""
    rcond(F::UmfpackLU) -> Float64

Return UMFPACK's rough estimate of the reciprocal condition number of the
factorized matrix, computed from the diagonal of the factor alone: the smallest
entry of `abs.(diag(F.U))` divided by the largest.

This is much cheaper than a norm-based estimate such as `cond(A, 1)`, but also
much cruder, and it describes the matrix UMFPACK actually factorized rather
than `A` itself. UMFPACK scales the rows of `A` before factorizing by default
(see `F.Rs`), so for instance every diagonal matrix reports `1`. Unlike the
Cholesky-based [`CHOLMOD.rcond`](@ref SuiteSparse.CHOLMOD.rcond), the value
is neither an upper nor a lower bound on `1 / cond(A, 2)`. Use it to detect a
singular or badly pivoted factorization, not to measure conditioning.

Returns `0` if the matrix is singular, and `1` if the matrix is 1-by-1.
`SparseArrays.rcond(F)` returns the same, also for `F'` and `transpose(F)`.

# Examples
```jldoctest
julia> F = lu(sparse([1.0 3.0; 0.0 1.0]));

julia> SuiteSparse.UMFPACK.rcond(F)
0.25

julia> minimum(abs, diag(F.U)) / maximum(abs, diag(F.U))
0.25

julia> SuiteSparse.UMFPACK.rcond(lu(sparse([1.0 2.0; 0.0 0.0]); check=false))
0.0
```
"""
function rcond(F::UmfpackLU)
    _ensure_numeric!(F)
    return F.info[JL_UMFPACK_RCOND]
end
sparse_rcond(F::UmfpackLU) = rcond(F)

### Solve with Factorization

# SparseArrays gives `ldiv!`, `rdiv!`, `\\` and `/` with `F`, `F'` and `transpose(F)` for any
# right-hand side from this method, for a dense `X` and `B` of eltype `T`, the same or apart.
_umfpack_sys(::typeof(identity)) = UMFPACK_A
_umfpack_sys(::typeof(adjoint)) = UMFPACK_At
_umfpack_sys(::typeof(transpose)) = UMFPACK_Aat
function sparse_ldiv!(X::StridedVecOrMat{T}, lu::UmfpackLU{T}, B::StridedVecOrMat{T}, op;
                       workspace::Union{Nothing,UmfpackWS} = nothing) where {T}
    LinearAlgebra.checkaliasing(X, lu)
    _check_workspace_aliasing(workspace, B)
    ws = workspace === nothing ? UmfpackWS(lu) : workspace
    sys = _umfpack_sys(op)
    if X === B
        # UMFPACK writes the solution apart from the right-hand side, so a solve in place
        # copies each column into the workspace first
        b = _rhscolumn(ws, T, size(B, 1))
        for col in axes(X, 2)
            solve!(view(X, :, col), lu, copyto!(b, view(B, :, col)), sys; workspace = ws)
        end
    else
        for col in axes(X, 2)
            solve!(view(X, :, col), lu, view(B, :, col), sys; workspace = ws)
        end
    end
    return X
end

for Tv in (:Float64, :ComplexF64), Ti in UmfpackIndexTypes
    # No lock version, used by the finalizers. These are idempotent: the C
    # routine nulls the pointer it is handed (a temporary `Ref`), so we null
    # the wrapper's own pointer as well, making a second call a no-op rather
    # than a double free.
    _free_symbolic = Symbol(umf_nm("free_symbolic", Tv, Ti))
    @eval function umfpack_free_symbolic(symbolic::Symbolic, ::Type{$Tv}, ::Type{$Ti})
        if _isnotnull(symbolic)
            r = Ref(symbolic.p)
            symbolic.p = C_NULL
            $_free_symbolic(r)
        end
        return symbolic
    end
    _free_numeric = Symbol(umf_nm("free_numeric", Tv, Ti))
    @eval function umfpack_free_numeric(numeric::Numeric, ::Type{$Tv}, ::Type{$Ti})
        if _isnotnull(numeric)
            r = Ref(numeric.p)
            numeric.p = C_NULL
            $_free_numeric(r)
        end
        return numeric
    end

    # A null object copies to a null object. The copy is wrapped before the status is
    # checked, so that its finalizer owns whatever UMFPACK returned.
    _copy_symbolic = Symbol(umf_nm("copy_symbolic", Tv, Ti))
    @eval function umfpack_copy_symbolic(symbolic::Symbolic{$Tv,$Ti})
        _isnull(symbolic) && return Symbolic{$Tv,$Ti}(C_NULL)
        tmp = Ref{Ptr{Cvoid}}(C_NULL)
        status = $_copy_symbolic(tmp, symbolic)
        res = Symbolic{$Tv,$Ti}(tmp[])
        umferror(status)
        return res
    end
    _copy_numeric = Symbol(umf_nm("copy_numeric", Tv, Ti))
    @eval function umfpack_copy_numeric(numeric::Numeric{$Tv,$Ti})
        _isnull(numeric) && return Numeric{$Tv,$Ti}(C_NULL)
        tmp = Ref{Ptr{Cvoid}}(C_NULL)
        status = $_copy_numeric(tmp, numeric)
        res = Numeric{$Tv,$Ti}(tmp[])
        umferror(status)
        return res
    end

    _report_symbolic = Symbol(umf_nm("report_symbolic", Tv, Ti))
    @eval umfpack_report_symbolic(lu::UmfpackLU{$Tv,$Ti}, level::Real=4; q=nothing) =
        @lock lu.lock begin
            umfpack_symbolic!(lu, q)
            old_prl = lu.control[JL_UMFPACK_PRL]
            lu.control[JL_UMFPACK_PRL] = level
            try
                @isok $_report_symbolic(lu.symbolic, lu.control)
            finally
                lu.control[JL_UMFPACK_PRL] = old_prl
            end
            lu
        end
    _report_numeric = Symbol(umf_nm("report_numeric", Tv, Ti))
    @eval umfpack_report_numeric(lu::UmfpackLU{$Tv,$Ti}, level::Real=4; q=nothing) =
        @lock lu.lock begin
            umfpack_numeric!(lu; q)
            old_prl = lu.control[JL_UMFPACK_PRL]
            lu.control[JL_UMFPACK_PRL] = level
            try
                @isok $_report_numeric(lu.numeric, lu.control)
            finally
                lu.control[JL_UMFPACK_PRL] = old_prl
            end
            lu
        end
    # the control and info arrays
    _defaults = Symbol(umf_nm("defaults", Tv, Ti))
    @eval function get_umfpack_control(::Type{$Tv}, ::Type{$Ti})
        LibSuiteSparse.init_suitesparse()
        control = Vector{Float64}(undef, UMFPACK_CONTROL)
        $_defaults(control)
        # Put julia's config here
        # disable iterative refinement by default Issue #122
        control[JL_UMFPACK_IRSTEP] = 0

        return control
    end
end

end # UMFPACK module
