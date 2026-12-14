# This file is a part of Julia. License is MIT: https://julialang.org/license

module SparseProcessTests
using Test, SparseArrays, SuiteSparse, LinearAlgebra, Serialization
isdefined(Main, :SparseTestHelpers) || Base.include(Main, joinpath(@__DIR__, "testhelpers.jl"))
using Main.SparseTestHelpers
Base.Experimental.@compiler_options optimize=0

include("testprocess.jl")

# A child process compiles everything it runs from scratch, so the standard suite starts
# one: `threads_child.jl` with four threads and one shared `lu` and `cholesky` factor.
@testset "threaded SuiteSparse tests" begin
    others = @static COMPREHENSIVE ? setdiff(pairwise((lu, cholesky, qr), (Float64, ComplexF64), itypes), threads_standard_cases()) : []
    for nt in (@static COMPREHENSIVE ? (1, 4) : (4,))
        @testset "default threads = $nt" begin
            cases = nt == 1 ? others[1:2:end] : [threads_standard_cases(); others]
            @test passes(threadsprocess(cases; threads=nt))
        end
    end
end
@static if COMPREHENSIVE
@testset "CHOLMOD ownership and lifetime, $Ti, $Tv" for (Ti, Tv) in ((first(itypes), Float64), (last(itypes), Float32))
    @test passes(lifetimeprocess(Ti, Tv))
end
end

@static if COMPREHENSIVE
@testset "a deserialized UmfpackLU initializes SuiteSparse before its first C call" begin
    mktemp() do path, io
        serialize(io, lu(sparse([4.0 1; 1 3])))
        close(io)
        script = """
            using LinearAlgebra, Serialization
            F = deserialize($(repr(path)))
            @test F \\ [1.0, 2.0] ≈ [4.0 1; 1 3] \\ [1.0, 2.0]
            L = SuiteSparse.LibSuiteSparse
            # the allocator is no longer the C library's, which it is until initialization
            @test L.SuiteSparse_config_malloc_func_get() != cglobal(:malloc)
            """
        @test passes(testprocess(script))
    end
end
end

@static if COMPREHENSIVE
@testset "sparselu's orderings initialize SuiteSparse before their first C call" begin
    # AMD and COLAMD allocate through SuiteSparse_config, which uses the C library's
    # `malloc` and `free` until it is initialized. The matrix is large enough to be ordered.
    for ordering in (:amd, :colamd)
        script = """
            using LinearAlgebra
            using SparseArrays: sparselu
            A = sparse(SymTridiagonal(fill(4.0, 50), fill(1.0, 49)))
            b = collect(1.0:50)
            @test sparselu(A; ordering = $(repr(ordering))) \\ b ≈ Matrix(A) \\ b
            L = SuiteSparse.LibSuiteSparse
            @test L.SuiteSparse_config_malloc_func_get() != cglobal(:malloc)
            @test L.SuiteSparse_config_free_func_get() != cglobal(:free)
            """
        @test passes(testprocess(script))
    end
end
end

@static if COMPREHENSIVE
@testset "the package image holds native code for `show` and `\\`" begin
    script = """
        using LinearAlgebra
        function cached(f, types)
            mi = Base.method_instance(f, types)
            return mi !== nothing && isdefined(mi, :cache) && mi.cache.invoke != C_NULL
        end
        S = SparseMatrixCSC{Float64,Int}
        if Base.JLOptions().use_pkgimages != 0
            @test cached(show, (typeof(IOBuffer()), MIME"text/plain", S))
            @test cached(\\, (S, Vector{Float64}))
            @test cached(sprand, (Int, Int, Float64))
        end
        """
    @test passes(testprocess(script))
end
end

end # module
