# SuiteSparse.jl

```@meta
DocTestSetup = quote
    using SparseArrays, SuiteSparse, LinearAlgebra
    using SuiteSparse: CHOLMOD, SPQR, UMFPACK
end
```

SuiteSparse.jl wraps the CHOLMOD, UMFPACK and SPQR solvers of
[SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse), which are licensed under
the GPL. Julia built with `USE_GPL_LIBS=0` leaves them out, and with them everything on
this page.

## [Solving linear systems](@id man-sparse-solving)

SparseArrays factorizes sparse matrices with its own LU and Cholesky, and `lu`,
`cholesky`, `ldlt`, `factorize` and `\` of a sparse matrix stay SparseArrays' when this
package is loaded. Its factorizations are called by their qualified names:

| Function | Returns | Library |
|:---------|:--------|:--------|
| [`CHOLMOD.cholesky`](@ref SuiteSparse.CHOLMOD.cholesky), [`CHOLMOD.ldlt`](@ref SuiteSparse.CHOLMOD.ldlt) | [`CHOLMOD.Factor`](@ref SuiteSparse.CHOLMOD.Factor) | CHOLMOD |
| [`UMFPACK.lu`](@ref SuiteSparse.UMFPACK.lu) | [`UMFPACK.UmfpackLU`](@ref SuiteSparse.UMFPACK.UmfpackLU) | UMFPACK |
| [`SPQR.qr`](@ref SuiteSparse.SPQR.qr) | [`SPQR.QRSparse`](@ref SuiteSparse.SPQR.QRSparse) | SPQR |
| [`SPQR.lq`](@ref SuiteSparse.SPQR.lq) | `SPQR.AdjointQRSparse`, the adjoint of `qr(A')` | SPQR |

Where SparseArrays has no sparse QR of its own, `qr`, `lq` and `rank` of a `SparseMatrixCSC`
are SPQR's, and so is the least squares solve `A \ b` of a tall `A` and the minimum-norm
solve of a wide one, which SparseArrays does through `qr` and `lq`. Without this package
they throw. Where SparseArrays has a sparse QR, `qr` is that one, and SPQR's is called as
`SPQR.qr` and `SPQR.lq`. `qr(A) \ b` of a wide `A` returns a basic solution, with the free variables
zero.

```jldoctest
julia> A = sparse([1.0 0 1 0; 0 1 0 1]); b = [1.0, 2.0];

julia> A \ b ≈ [0.5, 1.0, 0.5, 1.0]
true

julia> qr(A) \ b ≈ [1.0, 2.0, 0.0, 0.0]
true
```

### [Reusing a factorization](@id man-sparse-refactorize)

To solve several systems with one matrix, factorize once. `F \ B` takes a vector or a
matrix of right-hand sides, and `ldiv!(x, F, b)` writes into `x`.

`ldiv!` allocates scratch space on each call. To avoid that in a loop, create a workspace
once and pass it with the `workspace` keyword:
[`UMFPACK.UmfpackWS(F)`](@ref SuiteSparse.UMFPACK.UmfpackWS) for `lu`,
[`CHOLMOD.CholmodWS(F)`](@ref SuiteSparse.CHOLMOD.CholmodWS) for `cholesky` and `ldlt`,
and [`SPQR.SpqrWS(F)`](@ref SuiteSparse.SPQR.SpqrWS) for `qr`. A workspace can be reused,
but not by two calls at once; `similar(ws)` makes another one.

For a new matrix with the same sparsity pattern, `lu!(F, A2)`,
[`cholesky!`](@ref SuiteSparse.CHOLMOD.cholesky!)`(F, A2)` and `ldlt!(F, A2)` redo only
the numerical factorization, reusing the symbolic analysis in `F`.

The symbolic analysis is valid only for the pattern it was computed from, and an in-place
update of a `SparseMatrixCSC` can change that pattern: `A .= M .- c .* B` drops an entry
wherever the difference is zero. A [fixed-pattern matrix](https://docs.julialang.org/en/v1/stdlib/SparseArrays/) cannot
lose or gain an entry, so it can be refilled and refactorized any number of times:

```jldoctest
julia> A = SparseArrays.fixed(sparse([2.0 1 0; 0 3 1; 1 0 4])); b = [1.0, 2.0, 3.0];

julia> F = UMFPACK.lu(A); x = similar(b); ldiv!(x, F, b);

julia> A .= 2 .* A; nnz(A)
6

julia> lu!(F, A);

julia> F \ b ≈ x / 2
true
```

### Extracting the factors

The factorizations permute rows and columns to reduce fill-in, so the factors reproduce a
permuted `A`. Using `F.L` as if it were a factor of `A` gives wrong answers. Solve with
`F \ b` where you can.

| Factorization | Factors | Relation |
|:--------------|:--------|:---------|
| `lu` | `L`, `U`, `p`, `q`, `Rs` (row scaling) | `F.L * F.U == (F.Rs .* A)[F.p, F.q]` |
| `cholesky` | `L`, `p` | `L * L' == A[F.p, F.p]` with `L = sparse(F.L)` |
| `ldlt` | `LD`, `p` | `L * D * L' == A[F.p, F.p]`, with `D` on the diagonal of `sparse(F.LD)` and the unit triangular `L` below it |
| `qr` | `Q`, `R`, `prow`, `pcol` | `F.Q * F.R == A[F.prow, F.pcol]` |
| `lq` | `L`, `Q`, `prow`, `pcol` | `F.L * F.Q == A[F.prow, F.pcol]` |

The CHOLMOD factors are lazy: they support solves, and `sparse(F.L)` for `cholesky` or
`sparse(F.LD)` for `ldlt` materializes them. `F.PtL` (`P' * L`) and `F.UP` (`L' * P`)
include the permutation. The `Q` of `qr` is square and is never formed: products with it
return dense arrays.

```jldoctest
julia> S = sparse([4.0 1 0; 1 4 1; 0 1 4]); b = [1.0, 2.0, 3.0];

julia> C = CHOLMOD.cholesky(S);

julia> sparse(C.L) * sparse(C.L)' ≈ S[C.p, C.p]
true

julia> C.UP \ (C.PtL \ b) ≈ S \ b
true
```

### Failures

`cholesky` and `ldlt` take a `Symmetric` or `Hermitian` view, which reads one triangle,
or a matrix that is itself symmetric or Hermitian. Any other matrix throws an
`ArgumentError`.

A failed factorization throws a `PosDefException` (`cholesky`), a `ZeroPivotException`
(`ldlt`) or a `SingularException` (`lu`). With `check = false` it returns anyway, and
`issuccess(F)` tells whether it can be used.

```jldoctest
julia> N = sparse([1.0 2; 2 1]);

julia> issuccess(CHOLMOD.cholesky(N; check = false)), issuccess(CHOLMOD.ldlt(N; check = false))
(false, true)
```

## Multithreading and thread safety

A solve (`\` or `ldiv!`, with `F`, `F'` or `transpose(F)`) only reads the factorization,
and so do `det`, `logdet` and the factor properties. Any number of tasks can therefore use
one factorization at the same time. Give each task its own workspace, made with
`similar(ws)`, to avoid allocating in `ldiv!`.

```julia
F = UMFPACK.lu(A)    # or CHOLMOD.cholesky(A), or qr(A)
X = similar(B)
Threads.@threads for j in axes(B, 2)
    ldiv!(view(X, :, j), F, view(B, :, j))
end
```

A factorization must not be refactorized (`lu!`, `cholesky!`, `ldlt!`) or updated while
another task solves with it or reads its factors. A task that does so needs its own
`copy(F)`, which is independent of `F` and duplicates the memory of the factors.
Factorizing different matrices from different tasks needs no coordination.

Solves with a supernodal `cholesky` factor, which CHOLMOD chooses for larger matrices, do
not currently speed up when run from several threads, and can slow down
([SparseArrays.jl#1044](https://github.com/JuliaSparse/SparseArrays.jl/issues/1044)).

## Tuning the factorizations

The defaults suit most problems. These keywords change them; the docstring of each
function has the detail.

- `cholesky` and `ldlt` take `perm`, a permutation to use instead of CHOLMOD's
  fill-reducing ordering, and `shift`, to factorize `A + shift*I` without forming it.
- `lu` takes `q`, an initial column ordering, and `control`, UMFPACK's vector of settings.
  Unlike UMFPACK itself, this package turns iterative refinement off by default.
- `qr` takes `ordering`, the fill-reducing column ordering, and `tol`: columns whose norm
  drops to `tol` or below are treated as zero, which is how rank deficiency is detected.
  `rank(F)` is the numerical rank for that `tol`.

```jldoctest
julia> A = sparse([2.0 1 1; 1 2 0; 1 0 2]);

julia> nnz(CHOLMOD.cholesky(A)), nnz(CHOLMOD.cholesky(A; perm = 1:3))
(5, 6)

julia> B = sparse([1.0 1; 1 1; 1 1 + 1e-10]);

julia> rank(qr(B)), rank(qr(B; tol = 1e-8))
(2, 1)
```

## Using a different SuiteSparse build

By default the solvers use the SuiteSparse libraries of `SuiteSparse_jll`, which Julia bundles. To use another
build, such as one with GPU support, call
[`SuiteSparse.LibSuiteSparse.set_libdir!(dir)`](@ref SuiteSparse.LibSuiteSparse.set_libdir!)
before the first solver call, or set `JULIA_SUITESPARSE_LIBDIR` before starting Julia.
Packages that call `SuiteSparse_jll` directly are not affected.

```@meta
DocTestSetup = nothing
```

## API

### CHOLMOD

```@docs
SuiteSparse.CHOLMOD.Factor
SuiteSparse.CHOLMOD.Sparse
SuiteSparse.CHOLMOD.Dense
SuiteSparse.CHOLMOD.cholesky(::Union{SparseArrays.SparseMatrixCSC{T}, SparseArrays.SparseMatrixCSC{Complex{T}}, SparseArrays.LinearAlgebra.Symmetric{T,<:SparseArrays.SparseMatrixCSC}, SparseArrays.LinearAlgebra.Hermitian{Complex{T},<:SparseArrays.SparseMatrixCSC}, SparseArrays.LinearAlgebra.Hermitian{T,<:SparseArrays.SparseMatrixCSC}}) where {T<:Real}
SuiteSparse.CHOLMOD.cholesky!(::SuiteSparse.CHOLMOD.Factor, ::SparseArrays.SparseMatrixCSC{Float64})
SuiteSparse.CHOLMOD.ldlt(::Union{SparseArrays.SparseMatrixCSC{T}, SparseArrays.SparseMatrixCSC{Complex{T}}, SparseArrays.LinearAlgebra.Symmetric{T,<:SparseArrays.SparseMatrixCSC{T}}, SparseArrays.LinearAlgebra.Hermitian{Complex{T},<:SparseArrays.SparseMatrixCSC{Complex{T}}}, SparseArrays.LinearAlgebra.Hermitian{T,<:SparseArrays.SparseMatrixCSC{T}}}) where {T<:Real}
SuiteSparse.CHOLMOD.ldlt!(::SuiteSparse.CHOLMOD.Factor, ::SparseArrays.SparseMatrixCSC{Float64})
SuiteSparse.CHOLMOD.lowrankupdate(::SuiteSparse.CHOLMOD.Factor, ::AbstractArray)
SuiteSparse.CHOLMOD.lowrankupdate!(::SuiteSparse.CHOLMOD.Factor{Float64}, ::AbstractArray)
SuiteSparse.CHOLMOD.lowrankdowndate(::SuiteSparse.CHOLMOD.Factor, ::AbstractArray)
SuiteSparse.CHOLMOD.lowrankdowndate!(::SuiteSparse.CHOLMOD.Factor{Float64}, ::AbstractArray)
SuiteSparse.CHOLMOD.rcond
SuiteSparse.CHOLMOD.CholmodWS
```

### UMFPACK

```@docs
SuiteSparse.UMFPACK.UmfpackLU
SuiteSparse.UMFPACK.lu(::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}) where {Tv<:SuiteSparse.UMFPACK.UMFVTypes, Ti<:SuiteSparse.UMFPACK.UMFITypes}
SuiteSparse.UMFPACK.lu!(::SuiteSparse.UMFPACK.UmfpackLU, ::SparseArrays.AbstractSparseMatrixCSC)
SuiteSparse.UMFPACK.rcond
SuiteSparse.UMFPACK.UmfpackWS
Base.copy(::SuiteSparse.UMFPACK.UmfpackLU)
```

### SPQR

```@docs
SuiteSparse.SPQR.QRSparse
SuiteSparse.SPQR.qr(::SparseArrays.SparseMatrixCSC{Tv,Ti}) where {Ti<:SuiteSparse.CHOLMOD.ITypes, Tv<:Union{Float64,ComplexF64}}
SuiteSparse.SPQR.lq(::SparseArrays.SparseMatrixCSC)
SuiteSparse.SPQR.rank(::SuiteSparse.SPQR.QRSparse)
SuiteSparse.SPQR.rank(::SparseArrays.SparseMatrixCSC)
SuiteSparse.SPQR.SpqrWS
Base.:\(::SuiteSparse.SPQR.QRSparse, ::AbstractVecOrMat)
Base.:\(::SuiteSparse.SPQR.AdjointQRSparse, ::AbstractVecOrMat)
Base.copy(::SuiteSparse.SPQR.QRSparse)
```

### SuiteSparse libraries

```@docs
SuiteSparse.LibSuiteSparse.set_libdir!
SuiteSparse.LibSuiteSparse.libdir
SuiteSparse.LibSuiteSparse.init_suitesparse
```
