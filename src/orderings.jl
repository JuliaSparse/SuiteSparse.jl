# This file is a part of Julia. License is MIT: https://julialang.org/license

# The fill-reducing orderings AMD and COLAMD, which every build of Julia ships as
# BSD-licensed libraries, for SparseArrays' `sparselu` and any other solver written in Julia,
# through the ordering interface of SparseArrays. AMD and COLAMD take the pattern
# zero-based, so each shifts it in place, which the interface allows. They allocate their
# workspace through SuiteSparse_config, so each routine first sets its allocator to Julia's,
# as every other caller of the libraries does:
# a block from `malloc` that is freed with `jl_free` after another task's first solver call
# corrupts the heap.

import SparseArrays: ordering_permute!, default_ordering
using SparseArrays: SparseOrdering, SymmetricOrdering, ColumnOrdering

public AMDOrdering, COLAMDOrdering

using .LibSuiteSparse: init_suitesparse, amd_order, amd_l_order, colamd, colamd_l,
    colamd_recommended, colamd_l_recommended, COLAMD_STATS, AMD_INFO, AMD_LNZ, AMD_OK,
    AMD_OK_BUT_JUMBLED

# The entry points for the index type that matches `Int`. COLAMD orders the columns of an
# m×n pattern: it takes the row indices in a work array of the size it recommends and the
# column pointers, both zero-based, and returns the column order in place of the pointers;
# a null pointer selects its default knobs, and AMD's default control. AMD reports the fill
# it predicts in `info`.
@static if Int === Int64
    _colamd_recommended(nz::Int, m::Int, n::Int) = colamd_l_recommended(nz, m, n)
    _colamd!(m::Int, n::Int, work::Vector{Int}, ptr::Vector{Int}, stats::Vector{Int}) =
        colamd_l(m, n, length(work), work, ptr, C_NULL, stats)
    _amd!(n::Int, ptr::Vector{Int}, ind::Vector{Int}, perm::Vector{Int}, info::Vector{Float64}) =
        amd_l_order(n, ptr, ind, perm, C_NULL, info)
else
    _colamd_recommended(nz::Int, m::Int, n::Int) = colamd_recommended(nz, m, n)
    _colamd!(m::Int, n::Int, work::Vector{Int}, ptr::Vector{Int}, stats::Vector{Int}) =
        colamd(m, n, length(work), work, ptr, C_NULL, stats)
    _amd!(n::Int, ptr::Vector{Int}, ind::Vector{Int}, perm::Vector{Int}, info::Vector{Float64}) =
        amd_order(n, ptr, ind, perm, C_NULL, info)
end

"""
    SuiteSparse.AMDOrdering()

The approximate minimum degree ordering AMD of SuiteSparse, a `SparseArrays.SymmetricOrdering`:
it orders the pattern of `B + Bᵀ` for a square pattern `B`, and predicts the fill of the
Cholesky factor. It is the default symmetric ordering of the solvers written in Julia, which
take it as their keyword `ordering`; `SparseArrays.sparselu` takes it for `ordering = :amd`
and `:auto`. CHOLMOD and UMFPACK order with their own AMD, and take it as `ordering = :amd`.
"""
struct AMDOrdering <: SymmetricOrdering end

"""
    SuiteSparse.COLAMDOrdering()

The column approximate minimum degree ordering COLAMD of SuiteSparse, a
`SparseArrays.ColumnOrdering`: it orders the columns of a square or rectangular pattern for a
factorization that pivots on rows freely. It is the default column ordering of the solvers
written in Julia, which take it as their keyword `ordering`; `SparseArrays.sparselu` takes
it for `ordering = :colamd` and `:auto`. UMFPACK and SPQR order with their own COLAMD, and
take it as `ordering = :colamd`.
"""
struct COLAMDOrdering <: ColumnOrdering end

# What `ordering_permute!` returns where the library fails, for which a solver keeps the
# natural order: `false`. A SparseArrays from before `false` meant that reads it as a
# predicted fill of zero, and `nothing` as the failure. It is the one that still has a method
# of `ordering_permute!` for an ordering that defines none, and it is given `nothing`. This
# is decided once, when the package is compiled, against the SparseArrays that it loads.
const ORDERING_FAILED =
    hasmethod(ordering_permute!, Tuple{Vector{Int},SparseOrdering,Vector{Int},Vector{Int}}) ? nothing : false

default_ordering(::Type{SymmetricOrdering}) = AMDOrdering()
default_ordering(::Type{ColumnOrdering}) = COLAMDOrdering()

# CHOLMOD, UMFPACK and SPQR order with their own AMD and COLAMD, so that as the keyword
# `ordering` of their factorizations each of these objects is the symbol that names it for
# the solvers of SparseArrays. Any other value is the solver's to take or to refuse.
_ordering_symbol(::AMDOrdering) = :amd
_ordering_symbol(::COLAMDOrdering) = :colamd
_ordering_symbol(ordering) = ordering

# the pattern of a block of `n` columns, zero-based, in place, and its number of entries
function _zerobased!(colptr::Vector{Int}, rowval::Vector{Int}, n::Int)
    nz = colptr[n + 1] - 1
    @inbounds for j in 1:(n + 1)
        colptr[j] -= 1
    end
    @inbounds for k in 1:nz
        rowval[k] -= 1
    end
    return nz
end

# AMD and COLAMD are handed only a pattern that the ordering interface allows, whose `n`
# columns each store rows in `1:m`, and no row twice: COLAMD crashes the process on a column
# that stores a row twice. One pass over the entries with a mark for each row, in `mark`,
# which has `m` entries or more, throws for any other pattern before anything is written to
# it. The pass reads the pattern with bounds checks, so that what `_zerobased!` then shifts
# without them is inside `rowval`.
function check_ordering_pattern!(mark::Vector{Int}, name::String, colptr::Vector{Int},
                                 rowval::Vector{Int}, m::Int, n::Int)
    fill!(view(mark, 1:m), 0)
    for j in 1:n
        for k in colptr[j]:(colptr[j + 1] - 1)
            i = rowval[k]
            1 <= i <= m || throw_row_outside(name, j, i, m)
            @inbounds mark[i] == j && throw_row_twice(name, j, i)
            @inbounds mark[i] = j
        end
    end
    return nothing
end
@noinline throw_row_outside(name::String, j::Int, i::Int, m::Int) = throw(ArgumentError(
    lazy"`$name` cannot order a pattern of $m rows whose column $j stores row $i"))
@noinline throw_row_twice(name::String, j::Int, i::Int) = throw(ArgumentError(
    lazy"`$name` cannot order a pattern whose column $j stores row $i twice; the pattern of a matrix from `sparse(I, J, V)` stores each row of a column once"))

# COLAMD orders an m×n pattern itself, without the padding to a square one of SparseArrays'
# fallback, and an n×n one as the square form
ordering_permute!(perm::Vector{Int}, ::COLAMDOrdering, colptr::Vector{Int}, rowval::Vector{Int}) =
    _colamd_permute!(perm, colptr, rowval, length(perm))
function ordering_permute!(perm::Vector{Int}, ::COLAMDOrdering, colptr::Vector{Int},
                           rowval::Vector{Int}, m::Int)
    n = length(perm)
    m >= 0 || throw(ArgumentError(lazy"a pattern cannot have $m rows"))
    length(colptr) == n + 1 ||
        throw(DimensionMismatch(lazy"a pattern of $n columns needs `colptr` of length $(n + 1), got $(length(colptr))"))
    return _colamd_permute!(perm, colptr, rowval, m)
end

# COLAMD overwrites the row indices, which it needs at the length it recommends, and
# returns the zero-based column order in place of the pointers. The length is asked for
# first: it is more than the `m` marks of the check, and none for an `m` too large to order.
function _colamd_permute!(perm::Vector{Int}, colptr::Vector{Int}, rowval::Vector{Int}, m::Int)
    init_suitesparse()
    n = length(perm)
    len = Int(_colamd_recommended(colptr[n + 1] - 1, m, n))
    len == 0 && return ORDERING_FAILED
    check_ordering_pattern!(m <= n ? perm : Vector{Int}(undef, m), "COLAMDOrdering", colptr, rowval, m, n)
    _zerobased!(colptr, rowval, n)
    resize!(rowval, len)
    stats = Vector{Int}(undef, COLAMD_STATS)
    _colamd!(m, n, rowval, colptr, stats) == 1 || return ORDERING_FAILED
    @inbounds for t in 1:n
        perm[t] = colptr[t] + 1
    end
    return missing
end

# the entries AMD predicts below the diagonal of L, which it counts in a `Float64`
function ordering_permute!(perm::Vector{Int}, ::AMDOrdering, colptr::Vector{Int}, rowval::Vector{Int})
    init_suitesparse()
    n = length(perm)
    check_ordering_pattern!(perm, "AMDOrdering", colptr, rowval, n, n)
    _zerobased!(colptr, rowval, n)
    info = Vector{Float64}(undef, AMD_INFO)
    AMD_OK <= _amd!(n, colptr, rowval, perm, info) <= AMD_OK_BUT_JUMBLED || return ORDERING_FAILED
    @inbounds for t in 1:n
        perm[t] += 1
    end
    lnz = info[AMD_LNZ + 1]
    return lnz < typemax(Int) / 4 ? Int(lnz) : typemax(Int) ÷ 4
end
