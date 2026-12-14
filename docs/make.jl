# This file is a part of Julia. License is MIT: https://julialang.org/license

# `index.md` names SparseArrays' types in its `@docs` blocks, as in Julia's manual
using SparseArrays, SuiteSparse
using Documenter: Documenter, DocMeta, makedocs, deploydocs

DocMeta.setdocmeta!(SuiteSparse, :DocTestSetup, quote
    using SparseArrays, SuiteSparse, LinearAlgebra
    using SuiteSparse: CHOLMOD, SPQR, UMFPACK
end; recursive=true)

makedocs(
    modules = [SuiteSparse],
    sitename = "SuiteSparse.jl",
    pages = ["index.md"],
    # The same limits as Julia's manual, which renders this as one page.
    format = Documenter.HTML(size_threshold = 800 * 2^10, size_threshold_warn = 200 * 2^10),
    # the references to LinearAlgebra and SparseArrays resolve only in Julia's manual
    warnonly = [:cross_references],
    checkdocs = :public,
    )

deploydocs(repo = "github.com/JuliaSparse/SuiteSparse.jl.git", devbranch = "master")
