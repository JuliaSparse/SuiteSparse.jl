#!/usr/bin/env julia
# This file is a part of Julia. License is MIT: https://julialang.org/license

# The files that need the GPL SuiteSparse libraries are listed in `gpl_files`, and are
# included or run only under `Base.USE_GPL_LIBS`, so the rest, the BSD-licensed orderings
# AMD and COLAMD, builds and passes its tests without GPL libraries (see AGENTS.md). This
# lint fails when any other Julia file under `src/` or `test/` names a solver module, a
# solver factorization type or a SuiteSparse library, or factorizes a sparse literal, and
# when a listed file is missing. It cannot see a factorization of a sparse variable, so it
# is a backstop for review, not a replacement.

const roots = ("src", "test")
# `LibSuiteSparse` binds every library, GPL or not, and loads one only when it is called
const gpl_files = Set([
    "src/LibSuiteSparse.jl", "src/wrappers.jl", "src/umfpack.jl", "src/cholmod.jl",
    "src/spqr.jl", "src/precompile.jl",
    "test/cholmod.jl", "test/cholmod_lifetime.jl", "test/umfpack.jl", "test/spqr.jl",
    "test/solvers.jl", "test/threads.jl", "test/threads_child.jl", "test/testprocess.jl",
    "test/issues.jl",
])
const solver_names = r"\b(CHOLMOD|UMFPACK|SPQR|LibSuiteSparse|SuiteSparse_jll|UmfpackLU|QRSparse|libcholmod|libumfpack|libspqr|libsuitesparseconfig)\b"
const sparse_factorization = r"\b(lu|qr|cholesky|ldlt|factorize)!?\(\s*(sparse|sprand|sprandn|spdiagm|spzeros|SparseMatrixCSC|SparseVector)\b"
# `src/SuiteSparse.jl` is the one other file that loads the solvers and assigns them to the
# names SparseArrays declares, or reexports those of a SparseArrays that still ships them,
# and `src/orderings.jl` imports the BSD-licensed ordering routines (AMD, COLAMD) from
# `LibSuiteSparse`.
const allowed = r"^\s*(include\(\"LibSuiteSparse\.jl\"\)$|(using|import) \.LibSuiteSparse\b|const (LibSuiteSparse|UMFPACK|CHOLMOD|SPQR) = SparseArrays\.\3$|const SOLVERS = \(; UMFPACK, CHOLMOD, SPQR\)$|setglobal!\(SparseArrays, :LibSuiteSparse, LibSuiteSparse\)$|@static if !?isdefined\(SparseArrays, :LibSuiteSparse\)$)"
const is_gha = something(tryparse(Bool, get(ENV, "GITHUB_ACTIONS", "false")), false)

function files_to_check(repo)
    paths = String[]
    for root in roots, (dir, _, names) in walkdir(joinpath(repo, root)), name in names
        # `gpl_files` separates with `/`, as Windows paths do not
        path = join(splitpath(relpath(joinpath(dir, name), repo)), '/')
        endswith(name, ".jl") && !(path in gpl_files) && push!(paths, path)
    end
    return sort!(paths)
end

function check_file(repo, path)
    errors = Tuple{Int,String}[]
    in_docstring = false
    for (lineno, line) in enumerate(eachline(joinpath(repo, path)))
        toggles = isodd(count("\"\"\"", line))
        if in_docstring || toggles
            toggles && (in_docstring = !in_docstring)
            continue
        end
        (startswith(lstrip(line), '#') || occursin(allowed, line)) && continue
        m = something(match(solver_names, line), match(sparse_factorization, line), Some(nothing))
        m === nothing || push!(errors, (lineno, m.match))
    end
    return errors
end

function check_gpl_usage()
    repo = dirname(@__DIR__)
    nerrors = 0
    for path in sort!(collect(gpl_files))
        isfile(joinpath(repo, path)) && continue
        nerrors += 1
        msg = "$path is listed in `gpl_files` but does not exist"
        println(stderr, msg)
        is_gha && println(stdout, "::error title=GPL usage check::", msg)
    end
    for path in files_to_check(repo), (lineno, text) in check_file(repo, path)
        nerrors += 1
        msg = "`$text` in a file not listed in `gpl_files` of .ci/check-gpl-usage.jl"
        println(stderr, "$path:$lineno -- $msg")
        is_gha && println(stdout, "::error title=GPL usage check,file=", path, ",line=", lineno, "::", msg)
    end
    if nerrors == 0
        println(stderr, "GPL usage check found no issues.")
        exit(0)
    else
        println(stderr, "GPL usage check found $nerrors issues.")
        exit(1)
    end
end

check_gpl_usage()
