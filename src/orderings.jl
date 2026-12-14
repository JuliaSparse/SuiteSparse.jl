# This file is a part of Julia. License is MIT: https://julialang.org/license

# The fill-reducing orderings of SparseArrays' `sparselu`, from the BSD-licensed AMD and
# COLAMD, which every build of Julia ships. SparseArrays falls back to the natural order
# for any arguments; these methods are more specific. Each orders a block of `n` columns
# from its zero-based pattern `ptr`, `ind`, and writes the zero-based column order to
# `perm`. AMD and COLAMD allocate their workspace through SuiteSparse_config, so each
# routine first sets its allocator to Julia's, as every other caller of the libraries does:
# a block from `malloc` that is freed with `jl_free` after another task's first solver call
# corrupts the heap.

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

# COLAMD overwrites `ind`, which it needs at the length it recommends, and `ptr`
function SparseArrays._colamd_order!(perm::Vector{Int}, n::Int, ptr::Vector{Int}, ind::Vector{Int})
    init_suitesparse()
    len = Int(_colamd_recommended(length(ind), n))
    len == 0 && return false
    resize!(ind, len)
    stats = Vector{Int}(undef, COLAMD_STATS)
    _colamd!(n, ind, ptr, stats) == 1 || return false
    copyto!(perm, 1, ptr, 1, n)
    return true
end

# the entries AMD predicts below the diagonal of L
function SparseArrays._amd_order!(perm::Vector{Int}, n::Int, ptr::Vector{Int}, ind::Vector{Int})
    init_suitesparse()
    info = Vector{Float64}(undef, AMD_INFO)
    AMD_OK <= _amd!(n, ptr, ind, perm, info) <= AMD_OK_BUT_JUMBLED || return nothing
    return info[AMD_LNZ + 1]
end
