module DifferenceEquations

using CommonSolve: CommonSolve, solve, init, solve!
using ConcreteStructs: @concrete
using Base: ismutable
using LinearAlgebra: LinearAlgebra, Diagonal, NoPivot, Symmetric, cholesky,
    cholesky!, dot, ldiv!, lmul!, mul!, transpose!
using Random: randn!
using SciMLBase: SciMLBase, @add_kwonly, NullParameters, promote_tspan, AbstractDEProblem,
    AbstractRODESolution, ODEFunction, remake, ConstantInterpolation, build_solution, ReturnCode,
    get_concrete_u0, get_concrete_p, isconcreteu0, promote_u0
using StaticArrays: StaticArrays, SVector, SMatrix, StaticMatrix
using SymbolicIndexingInterface: SymbolicIndexingInterface, SymbolCache, variable_index

include("utilities_bangbang.jl")
include("utilities.jl")
include("problems/state_space_problems.jl")
include("problems/quadratic_state_space_problems.jl")
include("solutions/state_space_solutions.jl")
include("solve.jl")
include("caches.jl")
include("workspace.jl")
include("algorithms/linear.jl")
include("algorithms/generic.jl")
include("algorithms/quadratic.jl")
include("precompilation.jl")

# Exports
export AbstractStateSpaceProblem, LinearStateSpaceProblem, StateSpaceProblem
export QuadraticStateSpaceProblem, PrunedQuadraticStateSpaceProblem
export StateSpaceSolution, DirectIteration, KalmanFilter, ConditionalLikelihood
export StateSpaceWorkspace

export solve, init, solve!, remake

end # module
