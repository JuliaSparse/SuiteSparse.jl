# AGENTS.md

Guidance for agents and other contributors to SuiteSparse.jl, the Julia wrappers of
SuiteSparse for the matrices of SparseArrays: the GPL solvers CHOLMOD, UMFPACK and SPQR, and
the BSD-licensed orderings AMD and COLAMD that SparseArrays' `sparselu` uses.

## SparseArrays

The wrappers lived in SparseArrays until v1.15, and SparseArrays loads this package, so a
user sees them as part of it:

- **No breakage.** The solvers give sparse `lu`, `cholesky`, `ldlt`, `qr` and `lq`, and the
  `\`, `factorize`, `det` and `logdet` built on them, through internal hooks of SparseArrays
  (`_lu_eltype`, `_factorindtype`, `_sparse_ldiv`, `_hermitian_ldiv` and the rest that the
  sources import). `src/orderings.jl` gives `sparselu` AMD and COLAMD through its hooks
  `_amd_order!` and `_colamd_order!`. A change to a hook needs a paired PR there.
- **This package owns the names.** Its `__init__` assigns its modules and index helpers to
  the globals SparseArrays declares for them.
- **An older SparseArrays keeps its copy.** While SparseArrays defines `LibSuiteSparse`,
  `src/SuiteSparse.jl` reexports its `LibSuiteSparse`, `UMFPACK`, `CHOLMOD` and `SPQR`
  instead of including the files here. A second copy would overwrite SparseArrays'
  methods, and a second `LibSuiteSparse` would define C struct types that its pointers do
  not match. This goes once Julia ships a SparseArrays without them.

## The GPL boundary

The files that depend on the GPL libraries are listed in `.ci/check-gpl-usage.jl`:
`LibSuiteSparse.jl`, its `wrappers.jl`, and the solvers and their tests. A new solver file
goes on that list. `Base.USE_GPL_LIBS` is checked once per tree, with `@static`: where
`src/SuiteSparse.jl` includes or reexports the solvers and where `test/runtests.jl` lists
their suites. `LibSuiteSparse` binds every library, and loads one only when it is called;
the one import from it outside the listed files is that of AMD and COLAMD, which every
build ships, into `src/orderings.jl`. Their tests, `test/orderings.jl`, pass on a build
without GPL libraries. The lint fails when another file names a solver or factorizes a
sparse literal, but cannot see a factorization of a sparse variable.

## Commands

```sh
julia +nightly .ci/test_and_change_uuid.jl   # while Julia ships SuiteSparse as a stdlib
julia +nightly --project -e 'using Pkg; Pkg.test()'
julia +nightly --project -e 'using Pkg; Pkg.test(test_args=["--comprehensive"])'
julia .ci/check-gpl-usage.jl
```

On a nightly whose SparseArrays ships the solvers, the tests run SparseArrays' copies. To
run the solvers here, `Pkg.develop` SparseArrays `main` first, as CI does.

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
