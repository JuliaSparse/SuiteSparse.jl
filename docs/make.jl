# This file is a part of Julia. License is MIT: https://julialang.org/license

using SuiteSparse
using Documenter: Documenter, DocMeta, makedocs, deploydocs

DocMeta.setdocmeta!(SuiteSparse, :DocTestSetup, quote
    using SparseArrays, SuiteSparse, LinearAlgebra
    using SuiteSparse: CHOLMOD, SPQR, UMFPACK
end; recursive=true)

makedocs(
    modules = [SuiteSparse],
    sitename = "SuiteSparse.jl",
    pages = ["index.md"],
    warnonly = [:cross_references, :missing_docs],
    )

deploydocs(repo = "github.com/JuliaSparse/SuiteSparse.jl.git")
