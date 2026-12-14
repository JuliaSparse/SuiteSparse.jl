# AGENTS.md

Guidance for agents and other contributors to SuiteSparse.jl, the Julia wrappers of
SuiteSparse for the matrices of SparseArrays: the GPL solvers CHOLMOD, UMFPACK and SPQR, and
the BSD-licensed orderings AMD and COLAMD that SparseArrays' `sparselu` uses.

## The move from SparseArrays

The wrappers are moving here from SparseArrays, which will stop shipping them. Until then:

- **No breakage.** Loading this package changes nothing a user can see. The solvers keep
  every method SparseArrays gives them today: sparse `lu`, `cholesky`, `ldlt`, `qr`, `lq`,
  and the `\`, `factorize`, `det` and `logdet` built on them, through the same internal
  hooks of SparseArrays (`_lu_eltype`, `_factorindtype`, `_sparse_ldiv`,
  `_hermitian_ldiv` and the rest that the sources import). `src/orderings.jl` gives
  `sparselu` AMD and COLAMD through its hooks `_amd_order!` and `_colamd_order!`.
- **SparseArrays' copy wins.** While SparseArrays defines `LibSuiteSparse`,
  `src/SuiteSparse.jl` reexports its `LibSuiteSparse`, `UMFPACK`, `CHOLMOD` and `SPQR`
  instead of including the files here. A second copy would overwrite SparseArrays'
  methods, and a second `LibSuiteSparse` would define C struct types that its pointers do
  not match.
- **SparseArrays loads this package.** Once SparseArrays has dropped its copy, loading it
  loads this package, whose `__init__` assigns its modules and index helpers to the globals
  SparseArrays declares for them.
- **The files are copies.** `src/solvers/`, `test/solvers/`, `test/testhelpers.jl`,
  `test/SparseTestHelpers.jl`, `gen/`, `docs/src/index.md` and `.agents/skills/` come from
  SparseArrays `main`. Change them there, then run
  `julia .ci/sync_from_sparsearrays.jl path/to/SparseArrays.jl`, review the diff, and name
  the SparseArrays commit in the commit message. The script imports the helpers of
  `src/common.jl` from this package and the solver modules in the tests from
  `SuiteSparse`; when it reports a rule that no longer matches, adapt the rule.

## The GPL boundary

Everything that depends on the GPL libraries lives in `src/solvers/` and `test/solvers/`,
as it did in SparseArrays. `Base.USE_GPL_LIBS` is checked once per tree, with `@static`:
where `src/SuiteSparse.jl` includes the solvers and where `test/runtests.jl` lists their
suites. `LibSuiteSparse` binds every library, and loads one only when it is called; the
one import from it outside `src/solvers/` is that of AMD and COLAMD, which every build
ships, into `src/orderings.jl`. Their tests, `test/orderings.jl`, pass on a build without
GPL libraries. `.ci/check-gpl-usage.jl` enforces this, but cannot see a factorization of a
sparse variable.

## Commands

```sh
julia +nightly .ci/test_and_change_uuid.jl   # while Julia ships SuiteSparse as a stdlib
julia +nightly --project -e 'using Pkg; Pkg.test()'
julia +nightly --project -e 'using Pkg; Pkg.test(test_args=["--comprehensive"])'
julia .ci/check-gpl-usage.jl
```

On a nightly whose SparseArrays ships the solvers, the tests run SparseArrays' copies. To
run the copies here, `Pkg.develop` a SparseArrays without them first; CI has a job for that.

## Skills

- [`sparse-solvers`](.agents/skills/sparse-solvers/SKILL.md): any change to the solvers.
  The workspaces are `UmfpackWS`, `CholmodWS` and `SpqrWS`; `UmfpackLU` and
  `CHOLMOD.Factor` carry the `lock` field, and the immutable `QRSparse` has none. An
  UMFPACK solve writes its statistics to the workspace's `info`, never `F.info`; a
  lock-free CHOLMOD solve passes no `Bset`. Library handles belong to `LibSuiteSparse`.
- [`suitesparse-wrappers`](.agents/skills/suitesparse-wrappers/SKILL.md): regenerating
  `src/solvers/wrappers.jl`, and upgrading SuiteSparse, Clang.jl or JuliaFormatter.

## Tests

SuiteSparse selects the C entry point by index type. Standard mode tests the build's
`Int`, and the 32-bit CI job reaches the other entry points; comprehensive mode tests both
index types and runs `solvers/issues.jl`. Single-precision tests need well-conditioned
inputs. Explicit `GC.gc()` calls belong only in the isolated lifetime tests, where they
exercise finalization and rooting. Windows hangs have historically been CHOLMOD threading
under GitHub Actions.
