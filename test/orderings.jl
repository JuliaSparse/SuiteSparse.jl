# This file is a part of Julia. License is MIT: https://julialang.org/license

module OrderingsTests

# The AMD and COLAMD orderings of SparseArrays' `sparselu`, which this package provides.

using Test
using SparseArrays
using SparseArrays: sparselu, SparseLU, getcolptr
using LinearAlgebra
using Random
using SuiteSparse
isdefined(Main, :SparseTestHelpers) || Base.include(Main, joinpath(@__DIR__, "testhelpers.jl"))
using Main.SparseTestHelpers
Base.Experimental.@compiler_options optimize=0

@testset "sparselu: AMD and COLAMD reduce fill" begin
    # an arrow pointing the wrong way fills in completely in its natural order, and AMD,
    # which `:auto` takes for a symmetric pattern, turns it around
    n = 40
    A = sparse([1:n; fill(1, n - 1); 2:n], [1:n; 2:n; fill(1, n - 1)], [fill(4.0, n); fill(1.0, 2n - 2)])
    b = collect(1.0:n)
    for ordering in (:auto, :amd, SuiteSparse.AMDOrdering())
        F = sparselu(A; ordering)
        @test nnz(F.L) == 2n - 1
        @test F.L * F.U ≈ A[F.p, F.q]
        @test F \ b ≈ Matrix(A) \ b
    end
    # COLAMD on a grid
    k = 12
    T = sparse(SymTridiagonal(fill(2.0, k), fill(-1.0, k - 1)))
    G = kron(T, sparse(I, k, k)) + kron(sparse(I, k, k), T)
    F = sparselu(G; ordering=:colamd)
    @test nnz(F.L) < 0.8 * nnz(sparselu(G; ordering=:natural).L)
    @test F.q == sparselu(G; ordering=SuiteSparse.COLAMDOrdering()).q
    @test F \ ones(k^2) ≈ Matrix(G) \ ones(k^2)
end

@static if COMPREHENSIVE
@testset "sparselu: the ordering `:auto` chooses" begin
    rng = MersenneTwister(1990)
    # `:auto` takes AMD when the diagonal entries are acceptable pivots, which depends on
    # the tolerance, and COLAMD when they are not
    pattern(d) = sparse([1:60; 2:60; 3:60; 1; 1; 2], [1:60; 1:59; 1:58; 60; 59; 60], [fill(d, 60); fill(1.0, 120)])
    S = pattern(4.0)
    @test sparselu(S).q == sparselu(S; ordering=:amd).q != sparselu(S; ordering=:colamd).q
    W = pattern(0.5)
    @test sparselu(W).q == sparselu(W; ordering=:amd).q
    @test sparselu(W; tol=1).q == sparselu(W; ordering=:colamd, tol=1).q
    W = pattern(0.05)
    @test sparselu(W).q == sparselu(W; ordering=:colamd).q
    @test sparselu(W) \ ones(60) ≈ Matrix(W) \ ones(60)
    # A grid whose diagonal passes the pivot test at first, so `:auto` takes AMD, but whose
    # pivots then leave the diagonal at a tolerance of 0.1, above the default for an AMD
    # block: the factors outgrow AMD's prediction, and `:auto` orders again with COLAMD. The
    # values come from a fixed linear congruential sequence.
    k = 12
    T = sparse(SymTridiagonal(zeros(k), ones(k - 1)))
    P = kron(T, sparse(I, k, k)) + kron(sparse(I, k, k), T)
    state = 20
    V = map(1:nnz(P)) do _
        state = (1103515245 * state + 12345) % 2147483648
        u = state / 2147483648
        (u < 0.5 ? -1.0 : 1.0) * (0.5 + abs(2u - 1) / 2)
    end
    G = SparseMatrixCSC(k^2, k^2, copy(getcolptr(P)), copy(rowvals(P)), V) + 0.11I
    F, Famd = sparselu(G; tol=0.1), sparselu(G; ordering=:amd, tol=0.1)
    @test F.q != Famd.q
    @test nnz(F.L) + nnz(F.U) < 0.9 * (nnz(Famd.L) + nnz(Famd.U))
    @test F.L * F.U ≈ G[F.p, F.q]
    @test F \ ones(k^2) ≈ Matrix(G) \ ones(k^2)
    @test mismatch(G \ sparsevec([1], [1.0], k^2), Matrix(G) \ Vector(sparsevec([1], [1.0], k^2)); approx=true) === nothing
    # two such blocks, each ordered again on its own
    G2 = blockdiag(G, G)
    G2[1, k^2 + 1] = 1
    F = sparselu(G2; tol=0.1)
    @test F.L * F.U ≈ G2[F.p, F.q]
    @test F \ ones(2k^2) ≈ Matrix(G2) \ ones(2k^2)
    # the same orderings through the 32-bit index type of the matrix
    A = SparseMatrixCSC{Float64,Int32}(sprand(rng, 50, 50, 0.1) + 4I)
    for ordering in (:colamd, :amd)
        F = sparselu(A; ordering)
        @test F isa SparseLU{Float64,Int32} && F.L isa SparseMatrixCSC{Float64,Int32} && F.L * F.U ≈ A[F.p, F.q]
    end
end
end

end # module OrderingsTests
