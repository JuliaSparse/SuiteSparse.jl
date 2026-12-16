# This file is a part of Julia. License is MIT: https://julialang.org/license

# Runs the common factorizations and solves on Float64 and ComplexF64 matrices while the
# package image is built, so that their native code is cached, as SparseArrays did while it
# shipped the solvers. The calls are made from a function of this package: the image keeps
# the native code of another package's method, such as SparseArrays' `\`, only when code of
# this package calls it. A project can choose other default solvers with preferences of
# SparseArrays, so the calls that only UMFPACK and CHOLMOD take are made on theirs alone.
using LinearAlgebra: LinearAlgebra, Hermitian, cholesky, det, ldlt, logdet, lu, lu!, qr

function _precompile_workload(::Type{T}) where {T}
    A = sparse([1, 2, 3, 1, 3], [1, 2, 3, 3, 1], T[4, 5, 6, 1, 1])
    x = T[1, 2, 3]
    # not inlined, so that the image holds `\` itself, which any caller reaches
    @noinline(A \ x); qr(A) \ x
    F = lu(A); F \ x
    F isa UMFPACK.UmfpackLU && (lu!(F, A); det(F))
    H = Hermitian(A' * A + 10 * LinearAlgebra.I)
    C = cholesky(H); C \ x
    C isa CHOLMOD.Factor && logdet(C)
    ldlt(H) \ x
    return nothing
end

if Base.generating_output()
    _precompile_workload(Float64)
    _precompile_workload(ComplexF64)
end
