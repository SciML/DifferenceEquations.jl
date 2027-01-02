using DifferenceEquations, Random, Test
import DifferenceEquations: _init_model_state!!, _noise_matrix, _observation!!, _transition!!,
    alloc_cache, alloc_sol

@testset "Generic state-space interface" begin
    transition = function (x_next, x, w, p, t)
        x_next[1] = x[1] + w[1] + t
        return x_next
    end
    observation = (y, x, p, t) -> begin
        y[1] = 2 * x[1] + t
        return y
    end
    problem = StateSpaceProblem(
        transition, observation, [1.0], (0, 2);
        n_shocks = 1,
        n_obs = 1,
        noise = [[2.0], [3.0]],
    )

    function generic_solve(prob::AbstractStateSpaceProblem)
        workspace = init(prob, DirectIteration())
        return solve!(workspace)
    end

    solution = generic_solve(problem)
    @test solution isa StateSpaceSolution
    @test solution.u == [[1.0], [3.0], [7.0]]
    @test solution.z == [[2.0], [7.0], [16.0]]
    @test solution.t == [0, 1, 2]

    endpoint_workspace = init(problem, DirectIteration(); save_everystep = false)
    endpoint_solution = solve!(endpoint_workspace)
    @test endpoint_solution.u == [[1.0], [7.0]]
    @test endpoint_solution.z == [[2.0], [16.0]]
    @test endpoint_solution.t == [0, 2]
end

struct ExternalDirectIterationProblem{R} <: AbstractStateSpaceProblem
    u0::Vector{Float64}
    tspan::Tuple{Int, Int}
    p::Nothing
    noise::Nothing
    observables::Nothing
    observables_noise::R
    f::Nothing
end

struct QuietExternalCache
    noise::Nothing
end

struct NoisyExternalCache
    noise::Nothing
    R::Matrix{Float64}
    R_chol::Matrix{Float64}
end

_noise_matrix(::ExternalDirectIterationProblem) = nothing
_init_model_state!!(::ExternalDirectIterationProblem, cache) = nothing

function _transition!!(x_next, x, w, ::ExternalDirectIterationProblem, cache, t)
    x_next[1] = x[1] + 1
    return x_next
end

function _observation!!(y, x, ::ExternalDirectIterationProblem, cache, t)
    y[1] = 2 * x[1]
    return y
end

function alloc_sol(::ExternalDirectIterationProblem, ::DirectIteration, T)
    return (; u = [zeros(1) for _ in 1:T], z = [zeros(1) for _ in 1:T])
end
alloc_sol(prob::ExternalDirectIterationProblem, alg::DirectIteration, T, ::Val{false}) =
    alloc_sol(prob, alg, 2)

alloc_cache(::ExternalDirectIterationProblem{Nothing}, ::DirectIteration, T) =
    QuietExternalCache(nothing)
alloc_cache(::ExternalDirectIterationProblem, ::DirectIteration, T) =
    NoisyExternalCache(nothing, zeros(1, 1), zeros(1, 1))
alloc_cache(prob::ExternalDirectIterationProblem, alg::DirectIteration, T, ::Val{false}) =
    alloc_cache(prob, alg, T)

@testset "External DirectIteration caches" begin
    alg = DirectIteration()
    for (covariance, cache_type) in ((nothing, QuietExternalCache), ([0.25;;], NoisyExternalCache))
        @testset "$cache_type" begin
            prob = ExternalDirectIterationProblem([1.0], (0, 2), nothing, nothing, nothing, covariance, nothing)
            for save_everystep in (true, false)
                expected = save_everystep ? [[2.0], [4.0], [6.0]] : [[2.0], [6.0]]
                if !isnothing(covariance)
                    Random.seed!(82)
                    if save_everystep
                        expected = [y + 0.5 * randn(1) for y in expected]
                    else
                        expected[2] += 0.5 * randn(1)
                    end
                end

                Random.seed!(82)
                @test solve(prob, alg; save_everystep).z ≈ expected
                ws = init(prob, alg; save_everystep)
                @test ws.cache isa cache_type
                Random.seed!(82)
                @test solve!(ws).z ≈ expected
            end
        end
    end
end
