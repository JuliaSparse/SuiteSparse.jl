# This file is a part of Julia. License is MIT: https://julialang.org/license

module SuiteSparseSolversTests
using Test

using SparseArrays
using SuiteSparse
using SuiteSparse: CHOLMOD, SPQR, UMFPACK
using Random
using LinearAlgebra
include("testhelpers.jl")

@testset "loading SuiteSparse leaves lu, cholesky and \\ to SparseArrays" begin
    A = sparse([4.0 1 0; 1 4 1; 0 1 4])
    b = [1.0, 2, 3]
    # Where SparseArrays still ships a solver, it is SparseArrays' own, and this package
    # reexports it.
    @static if isdefined(SparseArrays, :UMFPACK)
        @test UMFPACK === SparseArrays.UMFPACK
    else
        @test lu(A) isa SparseArrays.Supernodal.SupernodalLU
    end
    @static if isdefined(SparseArrays, :CHOLMOD)
        @test CHOLMOD === SparseArrays.CHOLMOD
    else
        @test parentmodule(typeof(cholesky(Hermitian(A)))) === SparseArrays.Supernodal
    end
    @static if !isdefined(SparseArrays, :UMFPACK) && !isdefined(SparseArrays, :CHOLMOD)
        @test !(factorize(A) isa Union{CHOLMOD.Factor, UMFPACK.UmfpackLU})
    end
    @test A \ b ≈ Matrix(A) \ b
    @test UMFPACK.lu(A) isa UMFPACK.UmfpackLU{Float64}
    @test CHOLMOD.cholesky(A) isa CHOLMOD.Factor{Float64}
    @test CHOLMOD.ldlt(A) isa CHOLMOD.Factor{Float64}
    @test SPQR.qr(A) isa SPQR.QRSparse{Float64}
    # Where SparseArrays has no sparse QR of its own, `qr` is SPQR's
    @static if SPARSE_QR_IS_SPQR
        @test qr(A) isa SPQR.QRSparse{Float64}
    end
    tall = sparse([2.0 0; 1 3; 0 1])
    @test tall \ b ≈ Matrix(tall) \ b
end

@testset "explicit zeros" begin
    a = SparseMatrixCSC(2, 2, [1, 3, 5], [1, 2, 1, 2], [1.0, 0.0, 0.0, 1.0])
    @test UMFPACK.lu(a)\[2.0, 3.0] ≈ [2.0, 3.0]
    @test CHOLMOD.cholesky(a)\[2.0, 3.0] ≈ [2.0, 3.0]
end

@testset "AMD and COLAMD wrappers" begin
    L = SuiteSparse.LibSuiteSparse
    # an arrow matrix pointing the wrong way: a good ordering puts the full column last
    n = 30
    A = sparse([1:n; fill(1, n - 1); 2:n], [1:n; 2:n; fill(1, n - 1)], 1.0)
    T, amd, colamd, recommended = Int === Int64 ?
        (Int64, L.amd_l_order, L.colamd_l, L.colamd_l_recommended) :
        (Int32, L.amd_order, L.colamd, L.colamd_recommended)
    Ap = Vector{T}(getcolptr(A) .- 1)
    Ai = Vector{T}(rowvals(A) .- 1)
    p = Vector{T}(undef, n)
    info = Vector{Cdouble}(undef, L.AMD_INFO)
    @test amd(n, Ap, Ai, p, C_NULL, info) == L.AMD_OK
    @test isperm(p .+ 1) && p[end] == 0
    @test info[L.AMD_LNZ + 1] == n - 1
    # COLAMD takes the row indices in a work array of the size it recommends, and returns
    # the column order in place of the column pointers
    work = Vector{T}(undef, recommended(nnz(A), n, n))
    copyto!(work, Ai)
    stats = Vector{T}(undef, L.COLAMD_STATS)
    @test colamd(n, n, length(work), work, Ap, C_NULL, stats) == 1
    @test stats[L.COLAMD_STATUS + 1] == L.COLAMD_OK
    @test isperm(Ap[1:n] .+ 1)
end

@testset "LibSuiteSparse names are not imported into SuiteSparse" begin
    @test isdefined(SuiteSparse.LibSuiteSparse, :cholmod_l_start)
    @test isdefined(SuiteSparse.LibSuiteSparse, :umfpack_dl_symbolic)
    @test isdefined(SuiteSparse.LibSuiteSparse, :CHOLMOD_OK)
    @test !isdefined(SuiteSparse, :cholmod_l_start)
    @test !isdefined(SuiteSparse, :umfpack_dl_symbolic)
    @test !isdefined(SuiteSparse, :CHOLMOD_OK)
end

@testset "factorization of a fixed-pattern matrix" begin
    b = 0.1*fixture(Float64, 10, 10) + I
    a = SparseArrays.fixed(b)

    @test UMFPACK.lu(a) \ collect(1.0:10) ≈ Matrix(b) \ collect(1.0:10)
    @test b == a
    @test (SPQR.qr(a + a') \ collect(1.0:10); true)
    @test b == a
    @static if COMPREHENSIVE
    # qr and rank read a fixed matrix as the plain one
    @test SPQR.qr(a) \ collect(1.0:10) ≈ Matrix(b) \ collect(1.0:10)
    @test rank(a) == rank(Matrix(b)) == 10
    @test b == a
    end

    @static if COMPREHENSIVE
    G = SparseArrays.fixed(sparse([1.0 2 0; 2 1 2; 0 2 1]))
    for T in (Float64, ComplexF64), wrap in (identity, Hermitian)
        Z = SparseArrays.fixed(sparse(T[1 2 0; 2 1 2; 0 2 1]))
        b = T[1, 2, 3]
        @test CHOLMOD.ldlt(wrap(Z)) \ b ≈ Matrix(Z) \ b
        P = SparseArrays.fixed(sparse(T[4 1 0; 1 4 1; 0 1 4]))
        @test cholesky!(CHOLMOD.cholesky(wrap(Z + 5I)), wrap(P)) \ b ≈ Matrix(P) \ b
        @test ldlt!(CHOLMOD.ldlt(wrap(P)), wrap(Z)) \ b ≈ Matrix(Z) \ b
    end
    @test CHOLMOD.ldlt(Symmetric(G)) \ [1.0, 2, 3] ≈ Matrix(G) \ [1.0, 2, 3]
    end
end

@testset "ldiv! with and without a workspace, $name" for (name, fact, M) in (
        ("lu", UMFPACK.lu, sparse([4.0 1 0; 1 4 1; 0 1 4] + im * [0 1 0; 0 0 1; 1 0 0])),
        ("cholesky", CHOLMOD.cholesky, sparse(ComplexF64[4 1+im 0; 1-im 4 1; 0 1 4])),
        ("qr", qr, sparse([4.0 1 0; 1 4 1; 0 1 4] + im * [0 1 0; 0 0 1; 1 0 0])))
    F = fact(M)
    b = ComplexF64[1, 2, 3]
    ws = fact === UMFPACK.lu ? UMFPACK.UmfpackWS(F) :
         fact === CHOLMOD.cholesky ? CHOLMOD.CholmodWS(F) : SPQR.SpqrWS(F)
    # the adjoint of a Cholesky factorization solves the same system as the factorization,
    # so its transpose is the wrapper that takes a path of its own
    for wrap in (identity, (@static COMPREHENSIVE ? (adjoint, transpose) : fact === CHOLMOD.cholesky ? (transpose,) : (adjoint,))...)
        G, D = wrap(F), wrap(Matrix(M))
        x = D \ b
        # the default workspace and a matrix right-hand side do not depend on the wrapper
        @static if COMPREHENSIVE
        wrap === identity && @test ldiv!(similar(b), G, b) ≈ x
        end
        @test ldiv!(similar(b), G, b; workspace = ws) ≈ x
        @static if COMPREHENSIVE
        wrap === identity && @test ldiv!(G, copy(b)) ≈ x
        end
        @test ldiv!(G, copy(b); workspace = ws) ≈ x
        @static if COMPREHENSIVE
        wrap === identity && @test ldiv!(similar([b b]), G, [b b]; workspace = ws) ≈ [x x]
        # a workspace can be built from the wrapper as well
        if wrap !== identity
            wsG = fact === UMFPACK.lu ? UMFPACK.UmfpackWS(G) :
                  fact === CHOLMOD.cholesky ? CHOLMOD.CholmodWS(G) : SPQR.SpqrWS(G)
            @test typeof(wsG) === typeof(ws)
            @test ldiv!(similar(b), G, b; workspace = wsG) ≈ x
        end
        end
    end
end

@testset "ldiv! with a complex right-hand side and a real factorization, $name" for (name, fact) in (
        ("lu", UMFPACK.lu), ("cholesky", CHOLMOD.cholesky), ("qr", qr))
    A = sparse([4.0 1 0; 1 4 1; 0 1 4])
    F = fact(A)
    b = ComplexF64[1, 2im, 3 - im]
    x = Matrix(A) \ b
    ws = fact === UMFPACK.lu ? UMFPACK.UmfpackWS(F) :
         fact === CHOLMOD.cholesky ? CHOLMOD.CholmodWS(F) : SPQR.SpqrWS(F)
    @test ldiv!(similar(b), F, b; workspace = similar(ws)) ≈ x
    @static if COMPREHENSIVE
    @test typeof(similar(ws)) === typeof(ws) && similar(ws) !== ws
    @test ldiv!(F, copy(b)) ≈ x
    @test ldiv!(similar([b b]), F, [b 2b]; workspace = ws) ≈ [x 2x]
    for wrap in (adjoint, transpose)
        @test ldiv!(similar(b), wrap(F), b; workspace = ws) ≈ wrap(Matrix(A)) \ b
        @test ldiv!(wrap(F), copy(b)) ≈ wrap(Matrix(A)) \ b
    end
    # the sizes are checked before the solution is written
    y = fill(7.0 + 0im, 3)
    @test_throws DimensionMismatch ldiv!(y, F, ComplexF64[1, 2])
    @test all(==(7), y)
    end
end

end # module
