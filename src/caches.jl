# Cache allocation: pre-allocated solution output + scratch workspace buffers
# Named-tuple storage, vector-of-vectors format

# =============================================================================
# Solution output allocation (u, P, z — owned by workspace, returned to user)
# =============================================================================

"""
    alloc_sol(prob::LinearStateSpaceProblem, ::DirectIteration, T)

Allocate solution output arrays for DirectIteration.
"""
function alloc_sol(prob::LinearStateSpaceProblem, ::DirectIteration, T)
    (; u0, C) = prob
    M = isnothing(C) ? 0 : size(C, 1)
    return (;
        u = [alloc_like(u0) for _ in 1:T],
        z = isnothing(C) ? nothing : [alloc_like(u0, M) for _ in 1:T],
    )
end

"""
    alloc_sol(prob::LinearStateSpaceProblem, ::KalmanFilter, T)

Allocate solution output arrays for KalmanFilter (filtered means, covariances, observations).
"""
function alloc_sol(prob::LinearStateSpaceProblem, ::KalmanFilter, T)
    (; u0_prior_mean, u0_prior_var, C) = prob
    L = size(C, 1)
    return (;
        u = [alloc_like(u0_prior_mean) for _ in 1:T],
        P = [alloc_like(u0_prior_var) for _ in 1:T],
        z = [alloc_like(u0_prior_mean, L) for _ in 1:T],
    )
end

"""
    alloc_sol(prob::StateSpaceProblem, ::DirectIteration, T)

Allocate solution output arrays for generic StateSpaceProblem.
"""
function alloc_sol(prob::StateSpaceProblem, ::DirectIteration, T)
    (; u0, n_obs) = prob
    return (;
        u = [alloc_like(u0) for _ in 1:T],
        z = n_obs > 0 ? [alloc_like(u0, n_obs) for _ in 1:T] : nothing,
    )
end

# --- Quadratic solution output (same structure as linear) ---

function alloc_sol(prob::AnyQuadraticProblem, ::DirectIteration, T)
    (; u0, C_0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    return (;
        u = [alloc_like(u0) for _ in 1:T],
        z = isnothing(C_0) ? nothing : [alloc_like(u0, M) for _ in 1:T],
    )
end

# =============================================================================
# Scratch cache allocation (temporary workspace buffers only)
# =============================================================================

"""
    alloc_cache(prob::LinearStateSpaceProblem, ::DirectIteration, T)

Allocate scratch workspace for DirectIteration (noise buffers, loglik workspace).
"""
function alloc_cache(prob::LinearStateSpaceProblem, ::DirectIteration, T)
    (; B, C, u0) = prob
    M = isnothing(C) ? 0 : size(C, 1)
    has_obs_noise = !isnothing(prob.observables_noise)
    return _alloc_di_base_cache(B, u0, M, T, has_obs_noise)
end

_alloc_noise(B::AbstractMatrix, T) = [alloc_like(B, size(B, 2)) for _ in 1:(T - 1)]
_alloc_noise(B, T) = [Vector{eltype(B)}(undef, size(B, 2)) for _ in 1:(T - 1)]
_alloc_noise(::Nothing, T) = nothing

function _with_observation_noise_scratch(cache, prob, output)
    if output.z isa AbstractVector{<:Vector} && isnothing(prob.observables) &&
            cache.R_chol isa Matrix{<:Union{Float32, Float64}}
        return (; cache..., observation_noise_scratch = Vector{Float64}(undef, size(cache.R_chol, 1)))
    end
    return cache
end

@inline _observation_noise_scratch(cache) =
    hasproperty(cache, :observation_noise_scratch) ? cache.observation_noise_scratch : nothing

# --- Shared base cache for DirectIteration (noise + loglik workspace) ---

function _alloc_di_base_cache(B, u0, M, T, has_obs_noise)
    T_obs = T - 1
    return (;
        noise = _alloc_noise(B, T),
        R = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        R_chol = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        innovation = has_obs_noise ? [alloc_like(u0, M) for _ in 1:T_obs] : nothing,
        innovation_solved = has_obs_noise ? [alloc_like(u0, M) for _ in 1:T_obs] : nothing,
    )
end

# --- Unpruned quadratic cache (same as linear) ---

function alloc_cache(prob::QuadraticStateSpaceProblem, ::DirectIteration, T)
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    has_obs_noise = !isnothing(prob.observables_noise)
    return _alloc_di_base_cache(B, u0, M, T, has_obs_noise)
end

# --- Pruned quadratic cache (base + u_f buffer) ---

function alloc_cache(prob::PrunedQuadraticStateSpaceProblem, ::DirectIteration, T)
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    has_obs_noise = !isnothing(prob.observables_noise)
    base = _alloc_di_base_cache(B, u0, M, T, has_obs_noise)
    u_f = [alloc_like(u0) for _ in 1:T]
    return (; base..., u_f)
end

# =============================================================================
# ConditionalLikelihood allocation
# alloc_sol follows DirectIteration (z conditional on observation function).
# alloc_cache always allocates innovation buffers (has_obs_noise = true).
# =============================================================================

function alloc_sol(prob::LinearStateSpaceProblem, ::ConditionalLikelihood, T)
    (; u0, C) = prob
    M = isnothing(C) ? 0 : size(C, 1)
    return (;
        u = [alloc_like(u0) for _ in 1:T],
        z = isnothing(C) ? nothing : [alloc_like(u0, M) for _ in 1:T],
    )
end

function alloc_sol(prob::StateSpaceProblem, ::ConditionalLikelihood, T)
    (; u0, n_obs) = prob
    return (;
        u = [alloc_like(u0) for _ in 1:T],
        z = n_obs > 0 ? [alloc_like(u0, n_obs) for _ in 1:T] : nothing,
    )
end

function alloc_sol(prob::AnyQuadraticProblem, ::ConditionalLikelihood, T)
    (; u0, C_0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    return (;
        u = [alloc_like(u0) for _ in 1:T],
        z = isnothing(C_0) ? nothing : [alloc_like(u0, M) for _ in 1:T],
    )
end

function alloc_cache(prob::LinearStateSpaceProblem, ::ConditionalLikelihood, T)
    (; B, C, u0) = prob
    M = isnothing(C) ? length(u0) : size(C, 1)
    return _alloc_di_base_cache(B, u0, M, T, true)
end

function alloc_cache(prob::StateSpaceProblem, ::ConditionalLikelihood, T)
    (; u0, n_obs) = prob
    B = _noise_matrix(prob)
    M = n_obs > 0 ? n_obs : length(u0)
    T_obs = T - 1
    return (;
        noise = _alloc_noise(B, T),
        R = alloc_like(u0, M, M),
        R_chol = alloc_like(u0, M, M),
        innovation = [alloc_like(u0, M) for _ in 1:T_obs],
        innovation_solved = [alloc_like(u0, M) for _ in 1:T_obs],
    )
end

function alloc_cache(prob::QuadraticStateSpaceProblem, ::ConditionalLikelihood, T)
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? length(u0) : length(C_0)
    return _alloc_di_base_cache(B, u0, M, T, true)
end

function alloc_cache(prob::PrunedQuadraticStateSpaceProblem, ::ConditionalLikelihood, T)
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? length(u0) : length(C_0)
    base = _alloc_di_base_cache(B, u0, M, T, true)
    u_f = [alloc_like(u0) for _ in 1:T]
    return (; base..., u_f)
end

"""
    alloc_cache(prob::LinearStateSpaceProblem, ::KalmanFilter, T)

Allocate scratch workspace for KalmanFilter (prediction, innovation, gain buffers).
"""
function alloc_cache(prob::LinearStateSpaceProblem, ::KalmanFilter, T)
    (; A, B, C, u0_prior_mean, u0_prior_var) = prob
    N = length(u0_prior_mean)
    L = size(C, 1)
    T_obs = T - 1
    K_noise = size(B, 2)

    return (;
        mu_pred = [alloc_like(u0_prior_mean) for _ in 1:T_obs],
        sigma_pred = [alloc_like(u0_prior_var) for _ in 1:T_obs],
        A_sigma = [alloc_like(u0_prior_var) for _ in 1:T_obs],
        sigma_Gt = [alloc_like(u0_prior_var, N, L) for _ in 1:T_obs],
        innovation = [alloc_like(u0_prior_mean, L) for _ in 1:T_obs],
        innovation_cov = [alloc_like(u0_prior_var, L, L) for _ in 1:T_obs],
        S_chol = [alloc_like(u0_prior_var, L, L) for _ in 1:T_obs],
        innovation_solved = [alloc_like(u0_prior_mean, L) for _ in 1:T_obs],
        gain_rhs = [alloc_like(C) for _ in 1:T_obs],
        gain = [alloc_like(u0_prior_var, N, L) for _ in 1:T_obs],
        gainG = [alloc_like(u0_prior_var) for _ in 1:T_obs],
        KgSigma = [alloc_like(u0_prior_var) for _ in 1:T_obs],
        mu_update = [alloc_like(u0_prior_mean) for _ in 1:T_obs],
        B_prod = alloc_like(u0_prior_var),
        B_t = alloc_like(B, K_noise, N),
    )
end

"""
    alloc_cache(prob::StateSpaceProblem, ::DirectIteration, T)

Allocate scratch workspace for generic StateSpaceProblem.
"""
function alloc_cache(prob::StateSpaceProblem, ::DirectIteration, T)
    (; u0, n_obs) = prob
    B = _noise_matrix(prob)
    M = n_obs
    T_obs = T - 1
    has_obs_noise = !isnothing(prob.observables_noise) && M > 0
    return (;
        noise = _alloc_noise(B, T),
        R = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        R_chol = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        innovation = has_obs_noise ? [alloc_like(u0, M) for _ in 1:T_obs] : nothing,
        innovation_solved = has_obs_noise ? [alloc_like(u0, M) for _ in 1:T_obs] : nothing,
    )
end

# =============================================================================
# save_everystep=false allocation (endpoints only: 2-element sol, 1-slot cache)
# =============================================================================

# --- Shared base cache for endpoints (1-slot innovation buffers) ---

function _alloc_di_base_cache_endpoints(B, u0, M, T, has_obs_noise)
    return (;
        noise = _alloc_noise(B, T),
        R = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        R_chol = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        innovation = has_obs_noise ? [alloc_like(u0, M)] : nothing,
        innovation_solved = has_obs_noise ? [alloc_like(u0, M)] : nothing,
    )
end

# --- alloc_sol endpoints: DirectIteration ---

function alloc_sol(prob::LinearStateSpaceProblem, ::DirectIteration, T, ::Val{false})
    (; u0, C) = prob
    M = isnothing(C) ? 0 : size(C, 1)
    return (;
        u = [alloc_like(u0) for _ in 1:2],
        z = isnothing(C) ? nothing : [alloc_like(u0, M) for _ in 1:2],
    )
end

function alloc_sol(prob::StateSpaceProblem, ::DirectIteration, T, ::Val{false})
    (; u0, n_obs) = prob
    return (;
        u = [alloc_like(u0) for _ in 1:2],
        z = n_obs > 0 ? [alloc_like(u0, n_obs) for _ in 1:2] : nothing,
    )
end

function alloc_sol(prob::AnyQuadraticProblem, ::DirectIteration, T, ::Val{false})
    (; u0, C_0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    return (;
        u = [alloc_like(u0) for _ in 1:2],
        z = isnothing(C_0) ? nothing : [alloc_like(u0, M) for _ in 1:2],
    )
end

# --- alloc_cache endpoints: DirectIteration ---

function alloc_cache(prob::LinearStateSpaceProblem, ::DirectIteration, T, ::Val{false})
    (; B, C, u0) = prob
    M = isnothing(C) ? 0 : size(C, 1)
    has_obs_noise = !isnothing(prob.observables_noise)
    return _alloc_di_base_cache_endpoints(B, u0, M, T, has_obs_noise)
end

function alloc_cache(prob::StateSpaceProblem, ::DirectIteration, T, ::Val{false})
    (; u0, n_obs) = prob
    B = _noise_matrix(prob)
    M = n_obs
    has_obs_noise = !isnothing(prob.observables_noise) && M > 0
    return (;
        noise = _alloc_noise(B, T),
        R = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        R_chol = has_obs_noise ? alloc_like(u0, M, M) : nothing,
        innovation = has_obs_noise ? [alloc_like(u0, M)] : nothing,
        innovation_solved = has_obs_noise ? [alloc_like(u0, M)] : nothing,
    )
end

function alloc_cache(prob::QuadraticStateSpaceProblem, ::DirectIteration, T, ::Val{false})
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    has_obs_noise = !isnothing(prob.observables_noise)
    return _alloc_di_base_cache_endpoints(B, u0, M, T, has_obs_noise)
end

function alloc_cache(prob::PrunedQuadraticStateSpaceProblem, ::DirectIteration, T, ::Val{false})
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    has_obs_noise = !isnothing(prob.observables_noise)
    base = _alloc_di_base_cache_endpoints(B, u0, M, T, has_obs_noise)
    u_f = [alloc_like(u0) for _ in 1:2]
    return (; base..., u_f)
end

# --- alloc_sol endpoints: ConditionalLikelihood ---

function alloc_sol(prob::LinearStateSpaceProblem, ::ConditionalLikelihood, T, ::Val{false})
    (; u0, C) = prob
    M = isnothing(C) ? 0 : size(C, 1)
    return (;
        u = [alloc_like(u0) for _ in 1:2],
        z = isnothing(C) ? nothing : [alloc_like(u0, M) for _ in 1:2],
    )
end

function alloc_sol(prob::StateSpaceProblem, ::ConditionalLikelihood, T, ::Val{false})
    (; u0, n_obs) = prob
    return (;
        u = [alloc_like(u0) for _ in 1:2],
        z = n_obs > 0 ? [alloc_like(u0, n_obs) for _ in 1:2] : nothing,
    )
end

function alloc_sol(prob::AnyQuadraticProblem, ::ConditionalLikelihood, T, ::Val{false})
    (; u0, C_0) = prob
    M = isnothing(C_0) ? 0 : length(C_0)
    return (;
        u = [alloc_like(u0) for _ in 1:2],
        z = isnothing(C_0) ? nothing : [alloc_like(u0, M) for _ in 1:2],
    )
end

# --- alloc_cache endpoints: ConditionalLikelihood ---

function alloc_cache(prob::LinearStateSpaceProblem, ::ConditionalLikelihood, T, ::Val{false})
    (; B, C, u0) = prob
    M = isnothing(C) ? length(u0) : size(C, 1)
    return _alloc_di_base_cache_endpoints(B, u0, M, T, true)
end

function alloc_cache(prob::StateSpaceProblem, ::ConditionalLikelihood, T, ::Val{false})
    (; u0, n_obs) = prob
    B = _noise_matrix(prob)
    M = n_obs > 0 ? n_obs : length(u0)
    return (;
        noise = _alloc_noise(B, T),
        R = alloc_like(u0, M, M),
        R_chol = alloc_like(u0, M, M),
        innovation = [alloc_like(u0, M)],
        innovation_solved = [alloc_like(u0, M)],
    )
end

function alloc_cache(prob::QuadraticStateSpaceProblem, ::ConditionalLikelihood, T, ::Val{false})
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? length(u0) : length(C_0)
    return _alloc_di_base_cache_endpoints(B, u0, M, T, true)
end

function alloc_cache(
        prob::PrunedQuadraticStateSpaceProblem, ::ConditionalLikelihood, T, ::Val{false}
    )
    (; B, C_0, u0) = prob
    M = isnothing(C_0) ? length(u0) : length(C_0)
    base = _alloc_di_base_cache_endpoints(B, u0, M, T, true)
    u_f = [alloc_like(u0) for _ in 1:2]
    return (; base..., u_f)
end

# --- alloc_sol/alloc_cache endpoints: KalmanFilter ---

function alloc_sol(prob::LinearStateSpaceProblem, ::KalmanFilter, T, ::Val{false})
    (; u0_prior_mean, u0_prior_var, C) = prob
    L = size(C, 1)
    return (;
        u = [alloc_like(u0_prior_mean) for _ in 1:2],
        P = [alloc_like(u0_prior_var) for _ in 1:2],
        z = [alloc_like(u0_prior_mean, L) for _ in 1:2],
    )
end

function alloc_cache(prob::LinearStateSpaceProblem, ::KalmanFilter, T, ::Val{false})
    (; A, B, C, u0_prior_mean, u0_prior_var) = prob
    N = length(u0_prior_mean)
    L = size(C, 1)
    K_noise = size(B, 2)

    return (;
        mu_pred = [alloc_like(u0_prior_mean)],
        sigma_pred = [alloc_like(u0_prior_var)],
        A_sigma = [alloc_like(u0_prior_var)],
        sigma_Gt = [alloc_like(u0_prior_var, N, L)],
        innovation = [alloc_like(u0_prior_mean, L)],
        innovation_cov = [alloc_like(u0_prior_var, L, L)],
        S_chol = [alloc_like(u0_prior_var, L, L)],
        innovation_solved = [alloc_like(u0_prior_mean, L)],
        gain_rhs = [alloc_like(C)],
        gain = [alloc_like(u0_prior_var, N, L)],
        gainG = [alloc_like(u0_prior_var)],
        KgSigma = [alloc_like(u0_prior_var)],
        mu_update = [alloc_like(u0_prior_mean)],
        B_prod = alloc_like(u0_prior_var),
        B_t = alloc_like(B, K_noise, N),
    )
end
