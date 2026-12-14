# SuiteSparse

| **Documentation** | **Build Status** |
|:-----------------:|:----------------:|
| [![][docs-img]][docs-url] | [![][ci-img]][ci-url] [![][codecov-img]][codecov-url] |

[docs-img]: https://img.shields.io/badge/docs-blue.svg
[docs-url]: https://suitesparse.juliasparse.org/dev/

[ci-img]: https://github.com/JuliaSparse/SuiteSparse.jl/actions/workflows/ci.yml/badge.svg?branch=master
[ci-url]: https://github.com/JuliaSparse/SuiteSparse.jl/actions/workflows/ci.yml

[codecov-img]: https://codecov.io/gh/JuliaSparse/SuiteSparse.jl/branch/master/graph/badge.svg
[codecov-url]: https://codecov.io/gh/JuliaSparse/SuiteSparse.jl

SuiteSparse.jl wraps the GPL solvers of [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse)
for Julia's sparse matrices. They give the sparse `lu`, `cholesky`, `ldlt`, `qr` and `lq`
of SparseArrays, and the `\` and `factorize` built on them:

- `SuiteSparse.CHOLMOD`: supernodal Cholesky and LDLᵀ factorizations, refactorization and
  low-rank updates, and the `CHOLMOD.Sparse`, `CHOLMOD.Dense` and `CHOLMOD.Factor` types.
- `SuiteSparse.SPQR`: the sparse QR factorization (`QRSparse`), and the least-squares and
  minimum-norm solves built on it.
- `SuiteSparse.UMFPACK`: the multifrontal LU factorization (`UmfpackLU`).
- `SuiteSparse.LibSuiteSparse`: the generated low-level bindings.

```julia
using SparseArrays, LinearAlgebra, SuiteSparse
A = sparse([4.0 1 0; 1 3 1; 0 1 5])
lu(A)        # UMFPACK.UmfpackLU
cholesky(A)  # CHOLMOD.Factor
qr(A)        # SPQR.QRSparse
```

SparseArrays loads this package, so `lu`, `cholesky`, `qr` and `\` need only
`using SparseArrays`; load SuiteSparse.jl to use its modules by name. The SparseArrays of
Julia 1.14 and earlier ships the solvers itself.

The solvers are built only when Julia is built with GPL libraries (`Base.USE_GPL_LIBS`).

If you use this package in academic work please cite
[Julia](https://github.com/JuliaLang/julia/blob/master/CITATION.bib) and
[SuiteSparse, as well as the individual components you used](https://github.com/DrTimothyAldenDavis/SuiteSparse/blob/master/CITATION.bib).
