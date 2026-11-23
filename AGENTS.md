# AGENTS.md

Guidance for agents and other contributors to SuiteSparse.jl, the Julia wrappers of the
GPL solvers of SuiteSparse (CHOLMOD, UMFPACK, SPQR). They lived in SparseArrays.jl until
SparseArrays got its own LU and Cholesky; `gen/AGENTS.md` covers the generated wrappers.

- Loading this package must not change what `lu`, `cholesky`, `ldlt`, `factorize` or `\`
  do on SparseArrays or LinearAlgebra types. `UMFPACK.lu`, `CHOLMOD.cholesky` and
  `CHOLMOD.ldlt` are functions of their modules, not methods of LinearAlgebra's. Methods
  of Base and LinearAlgebra functions are defined only on the types of this package, with
  one exception: SPQR's `qr` (and `lq` and `rank`) of a `SparseMatrixCSC`, where
  SparseArrays has no sparse QR of its own. SparseArrays' fallbacks for those throw on
  `AbstractSparseMatrixCSC` (`SparseArrays._nosparseqr`); never define a method with the
  same signature as one of them, which would overwrite it. `SPQR.qr` and `SPQR.lq` are
  functions of the module, and the LinearAlgebra methods forward to them only where
  those fallbacks exist.
- A SparseArrays that still ships `UMFPACK` or `CHOLMOD` keeps it: `SuiteSparse.jl`
  reexports SparseArrays' module rather than including its own, which would overwrite
  its methods of SparseArrays functions. SPQR follows CHOLMOD. CI on a nightly whose
  SparseArrays still ships them tests SparseArrays' copies; this package's own run where
  SparseArrays has dropped them. Tests call the qualified names (`UMFPACK.lu`,
  `CHOLMOD.cholesky`, `SPQR.qr`), which work with either.
- Use the SparseArrays storage accessors (`getcolptr`, `getrowval`, `getnzval`), and copy
  any other SparseArrays internal into `src/internals.jl` rather than importing it.
- Run the tests with `julia +nightly --project -e 'using Pkg; Pkg.test()'`, and with
  `test_args=["--comprehensive"]` for the guarded cases and `issues.jl`.

- `wrappers.jl` is generated from the SuiteSparse headers by `gen/`. Never edit it by
  hand; `gen/AGENTS.md` covers regenerating it and upgrading SuiteSparse.
- Never throw a Julia exception from inside a C callback. Record the error, return, and
  check the status after the call.
- Own every C pointer exactly once. Anything that can throw between allocation and
  wrapping frees on the way out; multi-output calls initialize every output to null
  and free the siblings if wrapping one fails.
- `free!` nulls the wrapper's pointer so finalizers and repeated calls are no-ops.
  Keep wrappers rooted while reading through raw pointers.
- Guard the invariants the C side assumes (contiguous outputs, matching types, sorted
  and packed flags on CHOLMOD sparse structs). Drop stale state on failure and free
  eagerly on refactorization.
- The solvers work in double precision. Convert inputs explicitly; `float` is not a
  Float64 cast for generic eltypes. Convert results back and keep `\` type-stable.
- Accept strided right-hand sides and their adjoint and transpose wrappers.
- A factorization holds no solve scratch. `ldiv!` allocates its own, or takes a
  caller-owned one through the `workspace` keyword (`UmfpackWS`, `CholmodWS`, `SpqrWS`),
  for `F`, `F'` and `transpose(F)` alike.
- When the output of a solve may alias the right-hand side, `copy` the right-hand side.
  `Base.unalias` of a view copies its whole parent.
- A refactorization (`lu!`, `cholesky!`, `ldlt!`) checks size, eltype and symmetry
  before it writes to the factor, and a failed one leaves no stale factors behind.
- Initialization is lazy and process-once, done before the first C call rather than in
  `__init__`. Library handles belong to `LibSuiteSparse`; every submodule imports each
  symbol it uses explicitly, and never references a library by bare symbol.
- A factorization that can change after it is constructed (`UmfpackLU`, `CHOLMOD.Factor`)
  has one plain `ReentrantLock` field, named `lock`. Every call that writes to its
  mutable state (C factor objects, matrix arrays, status, control and info) holds that
  lock for the whole call, including argument checks that read the factor and any
  `issuccess` check after refactorization: `lu!`, `cholesky!`, `ldlt!`,
  `lowrankupdate!`. So does `copy`, and with it everything that copies the factor
  internally, such as `sparse(F)` and `nnz(F)` of a `CHOLMOD.Factor`.
- A call that only reads the factorization takes no lock, so that tasks can use one
  shared factor in parallel: solves (`\`, `ldiv!`), and `det`, `logabsdet`, `logdet`,
  `diag` and the factor properties. A factor must not be modified while another task
  reads it; that is the caller's to arrange, and the docs say so.
- A lock-free call writes nothing to the factorization. With UMFPACK a solve writes its
  statistics to the `info` of its `UmfpackWS` and `det` passes no `Info`, neither
  touches `F.info`, and both take the lock only to compute numeric factors that are
  missing. CHOLMOD's solve writes to the factor when it is given a `Bset`, so a
  lock-free solve must not pass one. Before making another C call lock-free, check in
  the SuiteSparse source that it does not write to the factor object.
- The three solvers offer the same calls: `copy` and `deepcopy` of `F`, `F'` and
  `transpose(F)`; `ldiv!` with two or three arguments, a `workspace`, and a complex
  right-hand side for a real factorization; a workspace built from `F`, `F'` or
  `transpose(F)`, and `similar` of a workspace. A method added to one goes to all three.
- Where a locked method calls another, rely on reentrancy or split out an unlocked
  kernel, whichever keeps hot paths to one acquisition.
- A `QRSparse` is immutable and nothing writes to its arrays after `qr` returns, so it
  has no lock and its solves run in parallel on one shared object. Keep it that way: a
  method that modifies a `QRSparse` in place would need a lock on every solve again.
- `copy(F)` is fully independent: it shares nothing that any call modifies, and it
  holds the source's lock while it reads any of that state. Parallel solves share
  one factor; a task that refactorizes it works on its own copy. Document threading in
  the docs.
- Never hold the locks of two factorizations at once: lock the source, make the private
  copy, release, then work on the copy. Finalizers never lock; an explicit `free!`
  locks and the finalizer calls an unlocked helper.
- Do not change ordering or tolerance defaults without an opt-in keyword.
- SuiteSparse selects the C entry point by index type. Standard mode tests the build's
  `Int`, and the 32-bit CI jobs reach the other entry points; comprehensive mode tests
  both index types. Single-precision tests need well-conditioned inputs. Explicit
  `GC.gc()` calls belong only in the isolated lifetime tests, where they exercise
  finalization and rooting.
  Windows hangs have historically been CHOLMOD threading under GitHub Actions.
