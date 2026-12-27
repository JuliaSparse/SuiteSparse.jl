# [SuiteSparse.jl](@id stdlib-sparse-solvers)

```@meta
DocTestSetup = :(using SparseArrays, SuiteSparse, LinearAlgebra)
```

SuiteSparse.jl wraps the CHOLMOD, UMFPACK and SPQR libraries of
[SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse), which are licensed under
the GPL, for the sparse matrices of SparseArrays. They give the sparse `lu`, `cholesky`,
`ldlt`, `qr` and `lq`, and the `\` and `factorize` built on them. SparseArrays loads this
package, so these need only `using SparseArrays`; load SuiteSparse.jl to use its modules by
name. Julia built with `USE_GPL_LIBS=0` leaves the solvers out, and with them everything on
this page except the [orderings](@ref man-sparse-solver-orderings) and
`LibSuiteSparse.init_suitesparse`.

## [Sparse factorizations](@id man-suitesparse-factorizations)

Sparse factorizations call SuiteSparse:

| Function | Returns | Library |
|:---------|:--------|:--------|
| [`cholesky`](@ref SuiteSparse.CHOLMOD.cholesky), [`ldlt`](@ref SuiteSparse.CHOLMOD.ldlt) | [`CHOLMOD.Factor`](@ref SuiteSparse.CHOLMOD.Factor) | CHOLMOD |
| [`lu`](@ref SuiteSparse.UMFPACK.lu) | [`UMFPACK.UmfpackLU`](@ref SuiteSparse.UMFPACK.UmfpackLU) | UMFPACK |
| [`qr`](@ref SuiteSparse.SPQR.qr) | [`SPQR.QRSparse`](@ref SuiteSparse.SPQR.QRSparse) | SPQR |
| `lq` | `SPQR.AdjointQRSparse`, the adjoint of `qr(A')` | SPQR |

Each library is a solver of SparseArrays' interface for solvers, and the default one of its
factorizations: [`CHOLMOD.CHOLMODSolver`](@ref SuiteSparse.CHOLMOD.CHOLMODSolver),
[`UMFPACK.UMFPACKSolver`](@ref SuiteSparse.UMFPACK.UMFPACKSolver) and
[`SPQR.SPQRSolver`](@ref SuiteSparse.SPQR.SPQRSolver), whose docstrings say which matrices
each takes.

UMFPACK works in `Float64` and `ComplexF64` with `Int32` or `Int64` indices, and `lu`
converts matrices of `Float16`, `Float32`, machine integers and rationals of them, real or
complex, to these.
Any other matrix, such as one of `BigFloat`, dual numbers or fixed-point numbers, or one
with another index type, is factorized in Julia, in its own arithmetic, by
[`SparseArrays.sparselu`](@ref), which orders the matrix to reduce fill. `lu` returns its
`SparseArrays.SparseLU`, and `\` and `factorize` use it too. Builds without the GPL-licensed
libraries do this for every sparse matrix.

`A \ b` and `factorize(A)` of a sparse `A` choose among these factorizations by the
structure and the element type of `A`:
[Solving linear systems](@ref man-sparse-linear-systems) in the SparseArrays manual describes the
choice. Two of its results are specific to these solvers:

* The LDLt factorization that `factorize` returns for a Hermitian matrix that is not
  positive definite does not pivot, so it can lose accuracy on a matrix with small diagonal
  entries even when that matrix is well conditioned; `lu(A)` and `A \ b` pivot.
* `qr(A) \ b` of a wide `A` returns a basic solution, with the free variables zero, where
  `A \ b` returns the minimum-norm solution, through `lq`.

```jldoctest
julia> factorize(sparse([4.0 1 0; 1 4 1; 0 1 4])) isa SuiteSparse.CHOLMOD.Factor
true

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
once with `SparseArrays.sparse_workspace(F)`, as for any sparse factorization, and pass it
with the `workspace` keyword, as in `ldiv!(x, F, b; workspace = ws)`. It is an
[`UMFPACK.UmfpackWS(F)`](@ref SuiteSparse.UMFPACK.UmfpackWS) for `lu`, a
[`CHOLMOD.CholmodWS(F)`](@ref SuiteSparse.CHOLMOD.CholmodWS) for `cholesky` and `ldlt`,
and an [`SPQR.SpqrWS(F)`](@ref SuiteSparse.SPQR.SpqrWS) for `qr`. A workspace can be reused,
but not by two calls at once; `similar(ws)` makes another one.

For a new matrix with the same sparsity pattern, `lu!(F, A2)`,
[`cholesky!`](@ref SuiteSparse.CHOLMOD.cholesky!)`(F, A2)` and `ldlt!(F, A2)` redo only
the numerical factorization, reusing the symbolic analysis in `F`. For the matrix
`A + C*C'` or `A - C*C'`, `lowrankupdate(F, C)` and `lowrankdowndate(F, C)` update a
`cholesky` or `ldlt` factorization `F` of a real `A` without factorizing anew, and
`lowrankupdate!` and `lowrankdowndate!` do so in place: see
[`SparseArrays.sparse_lowrankupdate!`](@ref SparseArrays.sparse_lowrankupdate!(::SuiteSparse.CHOLMOD.Factor{Tv,Ti}, ::SparseArrays.SparseMatrixCSC{Tv,Ti}) where {Tv<:SuiteSparse.CHOLMOD.VTypes,Ti}).

The symbolic analysis is valid only for the pattern it was computed from, and an in-place
update of a `SparseMatrixCSC` can change that pattern: `A .= M .- c .* B` drops an entry
wherever the difference is zero. A [fixed-pattern matrix](@ref man-sparse-fixed) cannot
lose or gain an entry, so it can be refilled and refactorized any number of times:

```jldoctest
julia> A = SparseArrays.fixed(sparse([2.0 1 0; 0 3 1; 1 0 4])); b = [1.0, 2.0, 3.0];

julia> F = lu(A); x = similar(b); ldiv!(x, F, b);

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

julia> C = cholesky(S);

julia> sparse(C.L) * sparse(C.L)' ≈ S[C.p, C.p]
true

julia> C.UP \ (C.PtL \ b) ≈ S \ b
true
```

### Failures

`cholesky` and `ldlt` take a `Hermitian` or a real `Symmetric` view, which reads one
triangle, or a matrix that is itself Hermitian: symmetric, if it is real. Any other matrix
throws an `ArgumentError`, a complex symmetric one that is not Hermitian among them.

A failed factorization throws a `PosDefException` (`cholesky`), a `ZeroPivotException`
(`ldlt`) or a `SingularException` (`lu`). With `check = false` it returns anyway, and
`issuccess(F)` tells whether it can be used. `lu` and `lu!` also take `allowsingular`, as
dense `lu` does: with `allowsingular = true` a singular matrix is not a failure, and
`issuccess(F; allowsingular = true)` is `true` for it. Its `det` is zero, and a solve with it
throws a `SingularException`.

A keyword that a solver does not take throws an `ArgumentError` that names the ones it takes.

```jldoctest
julia> N = sparse([1.0 2; 2 1]);

julia> issuccess(cholesky(N; check = false)), issuccess(ldlt(N; check = false))
(false, true)
```

## Multithreading and thread safety

A solve (`\` or `ldiv!`, with `F`, `F'` or `transpose(F)`) only reads the factorization,
and so do `det`, `logdet` and the factor properties. Any number of tasks can therefore use
one factorization at the same time. Give each task its own workspace, made with
`SparseArrays.sparse_workspace(F)` or `similar(ws)`, to avoid allocating in `ldiv!`: one
workspace shared by two tasks gives wrong results, without an error.

```julia
F = lu(A)                       # or cholesky(A), or qr(A)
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

- Every factorization takes `ordering`, the way to find a fill-reducing order of the
  columns, with the values that the solvers of SparseArrays take too: `:auto`, the default,
  is the library's choice, and `:natural` none, which keeps the columns in their order,
  but for the singletons that UMFPACK moves to the front and the dependent columns that
  SPQR moves to the end. `cholesky`, `ldlt` and `lu` take `:amd`, an approximate minimum
  degree ordering of a symmetric pattern, and `lu` and `qr` take `:colamd`, one of the
  columns of any pattern; for `lu` each also names the strategy by which UMFPACK chooses
  its pivots. [`SuiteSparse.AMDOrdering()`](@ref SuiteSparse.AMDOrdering) and
  [`SuiteSparse.COLAMDOrdering()`](@ref SuiteSparse.COLAMDOrdering) are taken as `:amd` and
  `:colamd`. `qr` also takes SPQR's constants, such as `SPQR.ORDERING_METIS`. In `lu!`,
  `cholesky!` and `ldlt!`, `:auto` keeps the order of the factorization. `lu!` takes the
  other values of `lu` too, and then computes the symbolic factorization anew; `cholesky!`
  and `ldlt!` always reuse the analysis, and take only `:auto`.
- `cholesky` and `ldlt` take `perm`, a permutation to use instead of CHOLMOD's
  fill-reducing ordering, and `shift`, to factorize `A + shift*I` without forming it.
- `lu` takes `q`, an initial column ordering, and `control`, UMFPACK's vector of settings.
  Unlike UMFPACK itself, this package turns iterative refinement off by default.
- `qr` takes `tol`: columns whose norm drops to `tol` or below are treated as zero, which
  is how rank deficiency is detected. `rank(F)` is the numerical rank for that `tol`.

```jldoctest
julia> A = sparse([2.0 1 1; 1 2 0; 1 0 2]);

julia> nnz(cholesky(A)), nnz(cholesky(A; perm = 1:3)), nnz(cholesky(A; ordering = :natural))
(5, 6, 6)

julia> B = sparse([1.0 1; 1 1; 1 1 + 1e-10]);

julia> rank(qr(B)), rank(qr(B; tol = 1e-8))
(2, 1)
```

```@meta
DocTestSetup = nothing
```

## [Sparse Linear Solvers API](@id stdlib-sparse-solvers-api)

```@docs
SuiteSparse
```

### [Orderings](@id man-sparse-solver-orderings)

```@docs
SuiteSparse.AMDOrdering
SuiteSparse.COLAMDOrdering
```

### CHOLMOD

```@docs
SuiteSparse.CHOLMOD.CHOLMODSolver
SuiteSparse.CHOLMOD.Factor
SuiteSparse.CHOLMOD.Sparse
SuiteSparse.CHOLMOD.Dense
SuiteSparse.CHOLMOD.cholesky(::Union{SparseArrays.SparseMatrixCSC{T}, SparseArrays.SparseMatrixCSC{Complex{T}}, SparseArrays.LinearAlgebra.Symmetric{T,<:SparseArrays.SparseMatrixCSC}, SparseArrays.LinearAlgebra.Hermitian{Complex{T},<:SparseArrays.SparseMatrixCSC}, SparseArrays.LinearAlgebra.Hermitian{T,<:SparseArrays.SparseMatrixCSC}}) where {T<:Real}
SuiteSparse.CHOLMOD.cholesky!(::SuiteSparse.CHOLMOD.Factor, ::SparseArrays.SparseMatrixCSC{Float64})
SuiteSparse.CHOLMOD.ldlt(::Union{SparseArrays.SparseMatrixCSC{T}, SparseArrays.SparseMatrixCSC{Complex{T}}, SparseArrays.LinearAlgebra.Symmetric{T,<:SparseArrays.SparseMatrixCSC{T}}, SparseArrays.LinearAlgebra.Hermitian{Complex{T},<:SparseArrays.SparseMatrixCSC{Complex{T}}}, SparseArrays.LinearAlgebra.Hermitian{T,<:SparseArrays.SparseMatrixCSC{T}}}) where {T<:Real}
SuiteSparse.CHOLMOD.ldlt!(::SuiteSparse.CHOLMOD.Factor, ::SparseArrays.SparseMatrixCSC{Float64})
SparseArrays.sparse_lowrankupdate!(::SuiteSparse.CHOLMOD.Factor{Tv,Ti}, ::SparseArrays.SparseMatrixCSC{Tv,Ti}) where {Tv<:SuiteSparse.CHOLMOD.VTypes,Ti}
SparseArrays.sparse_lowrankdowndate!(::SuiteSparse.CHOLMOD.Factor{Tv,Ti}, ::SparseArrays.SparseMatrixCSC{Tv,Ti}) where {Tv<:SuiteSparse.CHOLMOD.VTypes,Ti}
SuiteSparse.CHOLMOD.rcond
SuiteSparse.CHOLMOD.CholmodWS
```

### UMFPACK

```@docs
SuiteSparse.UMFPACK.UMFPACKSolver
SuiteSparse.UMFPACK.UmfpackLU
SuiteSparse.UMFPACK.lu(::SparseArrays.AbstractSparseMatrixCSC{Tv,Ti}) where {Tv<:SuiteSparse.UMFPACK.UMFVTypes, Ti<:SuiteSparse.UMFPACK.UMFITypes}
SuiteSparse.UMFPACK.lu!(::SuiteSparse.UMFPACK.UmfpackLU, ::SparseArrays.AbstractSparseMatrixCSC)
SuiteSparse.UMFPACK.rcond
SuiteSparse.UMFPACK.UmfpackWS
Base.copy(::SuiteSparse.UMFPACK.UmfpackLU)
```

### SPQR

```@docs
SuiteSparse.SPQR.SPQRSolver
SuiteSparse.SPQR.QRSparse
SuiteSparse.SPQR.qr(::SparseArrays.SparseMatrixCSC{Tv,Ti}) where {Ti<:SuiteSparse.CHOLMOD.ITypes, Tv<:Union{Float64,ComplexF64}}
SuiteSparse.SPQR.SpqrWS
Base.:\(::SuiteSparse.SPQR.QRSparse, ::AbstractVecOrMat)
Base.:\(::SuiteSparse.SPQR.AdjointQRSparse, ::AbstractVecOrMat)
Base.copy(::SuiteSparse.SPQR.QRSparse)
```

### SuiteSparse libraries

```@docs
SuiteSparse.LibSuiteSparse.init_suitesparse
```
