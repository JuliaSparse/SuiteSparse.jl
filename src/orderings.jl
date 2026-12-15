# This file is a part of Julia. License is MIT: https://julialang.org/license

# The fill-reducing orderings of SparseArrays' `sparselu`, from the BSD-licensed AMD and
# COLAMD, which every build of Julia ships, through the ordering interface of SparseArrays.
# AMD and COLAMD take the pattern of a block zero-based, so each shifts it in place, which
# the interface allows. They allocate their workspace through SuiteSparse_config, so each
# routine first sets its allocator to Julia's, as every other caller of the libraries does:
# a block from `malloc` that is freed with `jl_free` after another task's first solver call
# corrupts the heap.

import SparseArrays: ordering_permute!, default_ordering
using SparseArrays: SymmetricOrdering, ColumnOrdering

public AMDOrdering, COLAMDOrdering

using .LibSuiteSparse: init_suitesparse, amd_order, amd_l_order, colamd, colamd_l,
    colamd_recommended, colamd_l_recommended, COLAMD_STATS, AMD_INFO, AMD_LNZ, AMD_OK,
    AMD_OK_BUT_JUMBLED

# The entry points for the index type that matches `Int`. COLAMD takes the row indices
# in a work array of the size it recommends and the column pointers, both zero-based, and
# returns the column order in place of the pointers; a null pointer selects its default
# knobs, and AMD's default control. AMD reports the fill it predicts in `info`.
@static if Int === Int64
    _colamd_recommended(nz::Int, n::Int) = colamd_l_recommended(nz, n, n)
    _colamd!(n::Int, work::Vector{Int}, ptr::Vector{Int}, stats::Vector{Int}) =
        colamd_l(n, n, length(work), work, ptr, C_NULL, stats)
    _amd!(n::Int, ptr::Vector{Int}, ind::Vector{Int}, perm::Vector{Int}, info::Vector{Float64}) =
        amd_l_order(n, ptr, ind, perm, C_NULL, info)
else
    _colamd_recommended(nz::Int, n::Int) = colamd_recommended(nz, n, n)
    _colamd!(n::Int, work::Vector{Int}, ptr::Vector{Int}, stats::Vector{Int}) =
        colamd(n, n, length(work), work, ptr, C_NULL, stats)
    _amd!(n::Int, ptr::Vector{Int}, ind::Vector{Int}, perm::Vector{Int}, info::Vector{Float64}) =
        amd_order(n, ptr, ind, perm, C_NULL, info)
end

"""
    SuiteSparse.AMDOrdering()

The AMD ordering of SuiteSparse, for the keyword `ordering` of `SparseArrays.sparselu`: the
default symmetric ordering, which `ordering = :amd` and `:auto` take.
"""
struct AMDOrdering <: SymmetricOrdering end

"""
    SuiteSparse.COLAMDOrdering()

The COLAMD ordering of SuiteSparse, for the keyword `ordering` of `SparseArrays.sparselu`:
the default column ordering, which `ordering = :colamd` and `:auto` take.
"""
struct COLAMDOrdering <: ColumnOrdering end

default_ordering(::Type{SymmetricOrdering}) = AMDOrdering()
default_ordering(::Type{ColumnOrdering}) = COLAMDOrdering()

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

# COLAMD overwrites the row indices, which it needs at the length it recommends, and
# returns the zero-based column order in place of the pointers
function ordering_permute!(perm::Vector{Int}, ::COLAMDOrdering, colptr::Vector{Int}, rowval::Vector{Int})
    init_suitesparse()
    n = length(perm)
    nz = _zerobased!(colptr, rowval, n)
    len = Int(_colamd_recommended(nz, n))
    len == 0 && return nothing
    resize!(rowval, len)
    stats = Vector{Int}(undef, COLAMD_STATS)
    _colamd!(n, rowval, colptr, stats) == 1 || return nothing
    @inbounds for t in 1:n
        perm[t] = colptr[t] + 1
    end
    return missing
end

# the entries AMD predicts below the diagonal of L, which it counts in a `Float64`
function ordering_permute!(perm::Vector{Int}, ::AMDOrdering, colptr::Vector{Int}, rowval::Vector{Int})
    init_suitesparse()
    n = length(perm)
    _zerobased!(colptr, rowval, n)
    info = Vector{Float64}(undef, AMD_INFO)
    AMD_OK <= _amd!(n, colptr, rowval, perm, info) <= AMD_OK_BUT_JUMBLED || return nothing
    @inbounds for t in 1:n
        perm[t] += 1
    end
    lnz = info[AMD_LNZ + 1]
    return lnz < typemax(Int) / 4 ? Int(lnz) : typemax(Int) ÷ 4
end
