# This file is a part of Julia. License is MIT: https://julialang.org/license

# Copy the SuiteSparse wrappers, their generator, tests, docs and skills from a checkout of
# SparseArrays that still ships them, and adapt them to this package:
#
#     julia .ci/sync_from_sparsearrays.jl path/to/SparseArrays.jl
#
# The sources keep SparseArrays' text, except that the helpers that move here with them are
# imported from this package. Review the diff, and name the SparseArrays commit in the
# commit message.

const sa = only(ARGS)
const root = dirname(@__DIR__)
isdir(joinpath(sa, "src", "solvers")) ||
    error("$sa is not a SparseArrays checkout that ships the SuiteSparse wrappers")

src(path...) = joinpath(sa, path...)
dst(path...) = joinpath(root, path...)

function transform(f, from, to)
    text = read(from, String)
    new = f(text)
    mkpath(dirname(to))
    write(to, new)
end

# Replace `old` with `new`, and fail if `old` does not occur, so that an upstream change
# that a rule no longer matches is noticed.
function must_replace(text, pairs...)
    for (old, new) in pairs
        occursin(old, text) || error("not found: $(repr(old))")
        text = replace(text, old => new)
    end
    return text
end

# The helpers in `src/common.jl`, which the solvers imported from SparseArrays.
const moved = ("_check_workspace_aliasing", "StridedVecOrMatMaybeAdjOrTrans")
# The names the tests imported from SparseArrays, which this package binds either way.
const bound = ("CHOLMOD", "UMFPACK", "SPQR", "LibSuiteSparse",
               "increment", "increment!", "decrement", "decrement!")

# Take each of `names` out of the `using SparseArrays: …` statements, which may run over
# several lines, and import it with `imports(found)` instead.
function import_moved(text, names = moved, imports = found -> "import " * join(".." .* found, ", "))
    statement = r"^using (\.\.)?SparseArrays:(?:[^\n]*,[ \t]*\n)*[^\n]*$"m
    return replace(text, statement => function (stmt)
        listed = strip.(split(split(stmt, ':'; limit=2)[2], ','))
        found = filter(in(names), listed)
        isempty(found) && return stmt
        kept = filter(!in(names), listed)
        isempty(kept) && return imports(found)
        for name in found
            # a name followed by a comma takes the comma, and the last name the one before it
            follows = Regex("\\b$name,[ \\t]*")
            stmt = occursin(follows, stmt) ? replace(stmt, follows => "") :
                replace(stmt, Regex(",\\s*\\b$name(?![\\w!])") => "")
        end
        return stmt * "\n" * imports(found)
    end)
end

# The GPL code stays in `src/solvers/`, as in SparseArrays.
for f in ("LibSuiteSparse", "wrappers")
    cp(src("src", "solvers", "$f.jl"), dst("src", "solvers", "$f.jl"); force=true)
end
for f in ("umfpack", "cholmod", "spqr")
    transform(import_moved, src("src", "solvers", "$f.jl"), dst("src", "solvers", "$f.jl"))
end

for f in readdir(src("gen"))
    cp(src("gen", f), dst("gen", f); force=true)
end

transform(src(".agents", "skills", "sparse-solvers", "SKILL.md"),
          dst(".agents", "skills", "sparse-solvers", "SKILL.md")) do text
    must_replace(text,
        "so they live apart from the rest of the package, which\n" =>
        "so they live apart from SparseArrays, which\n")
end
transform(src(".agents", "skills", "suitesparse-wrappers", "SKILL.md"),
          dst(".agents", "skills", "suitesparse-wrappers", "SKILL.md")) do text
    must_replace(text,
        "3. Run BumpStdlibs to update the SparseArrays.jl version in Julia master.\n" =>
        "3. Run BumpStdlibs to update the SuiteSparse.jl version in Julia master, and the\n" *
        "   SparseArrays.jl one while SparseArrays still ships its copy of the solvers.\n")
end

# the solver modules and helpers by the name of this package, which has them either way
rename_modules(text) = replace(text,
    r"\bSparseArrays\.(CHOLMOD|UMFPACK|SPQR|LibSuiteSparse|increment!?|decrement!?)" => s"SuiteSparse.\1")

for f in ("testhelpers.jl", "SparseTestHelpers.jl")
    cp(src("test", f), dst("test", f); force=true)
end
for f in readdir(src("test", "solvers"))
    transform(src("test", "solvers", f), dst("test", "solvers", f)) do text
        text = rename_modules(text)
        text = import_moved(text, bound, found -> "using SuiteSparse: " * join(found, ", "))
        text = replace(text, r"^(\s*)using Test, SparseArrays$"m => s"\1using Test, SparseArrays, SuiteSparse",
                       r"^using Test, SparseArrays, LinearAlgebra, "m => "using Test, SparseArrays, SuiteSparse, LinearAlgebra, ")
        # load this package in every suite module that does not, before the helpers
        if !occursin(r"^using (?:\w+, )*SuiteSparse(?:,|$)"m, text)
            text = replace(text, "\ninclude(\"../testhelpers.jl\")" => "\nusing SuiteSparse\ninclude(\"../testhelpers.jl\")")
        end
        if f == "issues.jl"
            text = must_replace(text,
                "    # JuliaSparse/SuiteSparse.jl, which Julia ships as a stdlib, binds these at load time\n" =>
                "    # the names that the SuiteSparse stdlib has bound since the solvers moved to SparseArrays\n",
                "        @test isdefined(SparseArrays, name)\n" => "        @test isdefined(SuiteSparse, name)\n")
        end
        return text
    end
end

transform(src("docs", "src", "solvers.md"), dst("docs", "src", "index.md")) do text
    text = rename_modules(text)
    text = replace(text, r"\A```@meta\nEditURL = [^\n]*\n```\n\n" => "")
    return must_replace(text,
        "# [Sparse Linear Solvers](@id stdlib-sparse-solvers)" => "# [SuiteSparse.jl](@id stdlib-sparse-solvers)",
        "DocTestSetup = :(using SparseArrays, LinearAlgebra)" => "DocTestSetup = :(using SparseArrays, SuiteSparse, LinearAlgebra)",
        """
        The factorizations use the CHOLMOD, UMFPACK and SPQR libraries of SuiteSparse, which are
        licensed under the GPL.""" => """
        SuiteSparse.jl wraps the CHOLMOD, UMFPACK and SPQR libraries of
        [SuiteSparse](https://github.com/DrTimothyAldenDavis/SuiteSparse), which are licensed under
        the GPL, for the sparse matrices of SparseArrays. They give the sparse `lu`, `cholesky`,
        `ldlt`, `qr` and `lq`, and the `\\` and `factorize` built on them. While SparseArrays ships
        its own copy of these solvers, this package reexports SparseArrays' modules, so loading it
        changes nothing.""")
end

println("Copied from ", readchomp(`git -C $sa rev-parse --short HEAD`), "; review `git diff`.")
