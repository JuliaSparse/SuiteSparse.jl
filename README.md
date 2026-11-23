# SuiteSparse

| **Build Status** |
|:----------------:|
| [![][ci-img]][ci-url] [![][codecov-img]][codecov-url] |

[ci-img]: https://github.com/JuliaSparse/SuiteSparse.jl/actions/workflows/ci.yml/badge.svg?branch=master
[ci-url]: https://github.com/JuliaSparse/SuiteSparse.jl/actions/workflows/ci.yml

[codecov-img]: https://codecov.io/gh/JuliaSparse/SuiteSparse.jl/branch/master/graph/badge.svg
[codecov-url]: https://codecov.io/gh/JuliaSparse/SuiteSparse.jl

SuiteSparse.jl wraps the GPL solvers of [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse)
for Julia's sparse matrices:

- `SuiteSparse.CHOLMOD`: supernodal Cholesky and LDLᵀ factorizations (`CHOLMOD.cholesky`,
  `CHOLMOD.ldlt`), refactorization and low-rank updates, and the `CHOLMOD.Sparse`,
  `CHOLMOD.Dense` and `CHOLMOD.Factor` types.
- `SuiteSparse.SPQR`: the sparse QR factorization (`SPQR.qr`, `SPQR.lq`, `QRSparse`), and
  the least-squares and minimum-norm solves built on it.
- `SuiteSparse.UMFPACK`: the multifrontal LU factorization (`UMFPACK.lu`, `UmfpackLU`).
- `SuiteSparse.LibSuiteSparse`: the generated low-level bindings.

SparseArrays factorizes sparse matrices with its own pure-Julia LU and Cholesky, which
need no GPL library, so loading this package does not change what `lu`, `cholesky`,
`ldlt`, `factorize` or `\` do. Call the factorizations of this package by their qualified
names instead:

```julia
using SparseArrays, SuiteSparse
A = sparse([4.0 1 0; 1 3 1; 0 1 5])
F = SuiteSparse.UMFPACK.lu(A)        # UmfpackLU
C = SuiteSparse.CHOLMOD.cholesky(A)  # CHOLMOD.Factor
Q = SuiteSparse.SPQR.qr(A)           # SPQR.QRSparse
```

The one exception is `qr` (and `lq`, `rank` and the least-squares `\` of a rectangular
sparse matrix, which go through it): where SparseArrays has no sparse QR of its own, it
throws for these and points here, and loading this package makes them SPQR's.

Where the SparseArrays of a Julia version still ships UMFPACK or CHOLMOD, this package
reexports SparseArrays' modules, so `SuiteSparse.UMFPACK.lu` and the rest work there too.

The solvers are built only when Julia is built with GPL libraries (`Base.USE_GPL_LIBS`).

If you use this package in academic work please cite
[Julia](https://github.com/JuliaLang/julia/blob/master/CITATION.bib) and
[SuiteSparse, as well as the individual components you used](https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/master/CITATION.bib).
