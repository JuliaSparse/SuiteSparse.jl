# AGENTS.md

Guidance for agents and other contributors to SuiteSparse.jl, the Julia wrappers of
SuiteSparse for the matrices of SparseArrays: the GPL solvers CHOLMOD, UMFPACK and SPQR, and
the BSD-licensed orderings AMD and COLAMD that SparseArrays' `sparselu` uses.

## SparseArrays

The wrappers lived in SparseArrays until v1.15, and SparseArrays loads this package, so a
user sees them as part of it:

- **No breakage.** The solvers give sparse `lu`, `cholesky`, `ldlt`, `qr` and `lq`, and the
  `\`, `factorize`, `det` and `logdet` built on them. They plug into the solver interface of
  SparseArrays (`SparseSolver`, `solver_matrixtype`, `solver_factorize`, `default_solver`,
  and for `UmfpackLU`, a `SparseFactorization`, `solver_solve!` and `solver_refactorize!`):
  SparseArrays owns the methods of `lu`, `cholesky`, `ldlt` and `qr` for sparse matrices and
  hands each matrix, converted, to the default solver or to the one passed as `alg`. The
  orderings add methods to two internal hooks of SparseArrays, `_amd_order!` and
  `_colamd_order!`, through which `src/orderings.jl` gives `sparselu` AMD and COLAMD. Those
  are the only internal names of SparseArrays used here: the solvers use its public names,
  and `src/common.jl` holds their own copies of the helpers and dispatch aliases they share.
- **This package owns the names.** Its `__init__` assigns its modules to the globals
  SparseArrays declares for them.

## The GPL boundary

The files that depend on the GPL libraries are listed in `.ci/check-gpl-usage.jl`:
`LibSuiteSparse.jl`, its `wrappers.jl`, and the solvers and their tests. A new solver file
goes on that list. `Base.USE_GPL_LIBS` is checked once per tree, with `@static`: where
`src/SuiteSparse.jl` includes the solvers and where `test/runtests.jl` lists
their suites. `LibSuiteSparse` binds every library, and loads one only when it is called;
the one import from it outside the listed files is that of AMD and COLAMD, which every
build ships, into `src/orderings.jl`. Their tests, `test/orderings.jl`, pass on a build
without GPL libraries. The lint fails when another file names a solver or factorizes a
sparse literal, but cannot see a factorization of a sparse variable.

## Commands

```sh
julia +nightly --project -e 'using Pkg; Pkg.test()'
julia +nightly --project -e 'using Pkg; Pkg.test(test_args=["--comprehensive"])'
julia .ci/check-gpl-usage.jl
```

## Skills

- [`sparse-solvers`](.agents/skills/sparse-solvers/SKILL.md): any change to the solvers.
  The workspaces are `UmfpackWS`, `CholmodWS` and `SpqrWS`; `UmfpackLU` and
  `CHOLMOD.Factor` carry the `lock` field, and the immutable `QRSparse` has none. An
  UMFPACK solve writes its statistics to the workspace's `info`, never `F.info`; a
  lock-free CHOLMOD solve passes no `Bset`. Library handles belong to `LibSuiteSparse`.
- [`suitesparse-wrappers`](.agents/skills/suitesparse-wrappers/SKILL.md): regenerating
  `src/wrappers.jl`, and upgrading SuiteSparse, Clang.jl or JuliaFormatter.

## Tests

SuiteSparse selects the C entry point by index type. Standard mode tests the build's
`Int`, and the 32-bit CI job reaches the other entry points; comprehensive mode tests both
index types and runs `test/issues.jl`. Single-precision tests need well-conditioned
inputs. Explicit `GC.gc()` calls belong only in the isolated lifetime tests, where they
exercise finalization and rooting. Windows hangs have historically been CHOLMOD threading
under GitHub Actions.
