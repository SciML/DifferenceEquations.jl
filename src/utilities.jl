# Utilities for algorithms to handle different model variations
# (e.g., no observables, no observation equation, etc.)

# =============================================================================
# Noise handling — vector of vectors only
# =============================================================================

# Pass-through: already a vector of vectors
get_concrete_noise(prob, noise::AbstractVector{<:AbstractVector}, B, T) = noise

# No noise matrix: no noise regardless of noise argument
get_concrete_noise(prob, noise, B::Nothing, T) = nothing
get_concrete_noise(prob, noise::Nothing, B::Nothing, T) = nothing
# Disambiguation: B=nothing takes precedence
get_concrete_noise(prob, noise::AbstractVector{<:AbstractVector}, B::Nothing, T) = nothing

# Generate random noise as vector of vectors
function get_concrete_noise(prob, noise::Nothing, B, T)
    return [randn(eltype(B), size(B, 2)) for _ in 1:T]
end
function get_concrete_noise(prob, noise::Nothing, B::StaticMatrix{N, K, E}, T) where {N, K, E}
    noise_out = Vector{SVector{K, E}}(undef, length(1:T))
    isempty(noise_out) && return noise_out
    # Keep the dense RNG's bulk draws, which can differ from scalar draws.
    scratch = Vector{E}(undef, K)
    for t in eachindex(noise_out)
        @inbounds noise_out[t] = SVector{K, E}(randn!(scratch))
    end
    return noise_out
end

# =============================================================================
# Copy noise into cache buffers
# =============================================================================

"""
    copy_noise_to_cache!(cache_noise, noise)

Copy concrete noise into preallocated cache noise buffers.
"""
function copy_noise_to_cache!(cache_noise, noise)
    @inbounds for t in eachindex(cache_noise)
        cache_noise[t] = assign!!(cache_noise[t], noise[t])
    end
    return cache_noise
end

# =============================================================================
# Observables handling — vector of vectors only
# =============================================================================

"""
    get_observable(observables::AbstractVector{<:AbstractVector}, t)

Get observation at time t from vector-of-vectors observables.
"""
Base.@propagate_inbounds @inline get_observable(
    observables::AbstractVector{<:AbstractVector}, t
) = observables[t]

# =============================================================================
# Conditional size checking
# =============================================================================

maybe_check_size(m::AbstractVector, index::Integer, val::Integer) = (index == 1 ? length(m) == val : true)
maybe_check_size(m::Nothing, index::Integer, val::Integer) = true

# Size check for vector of vectors
function maybe_check_size(m::AbstractVector{<:AbstractVector}, index::Integer, val::Integer)
    if index == 1
        return isempty(m) || length(m[1]) == val
    elseif index == 2
        return length(m) == val
    end
    return true
end

# =============================================================================
# Ping-pong index for save_everystep=false (2-element buffer)
# =============================================================================

"""
    _u_idx_pingpong(t)

Ping-pong index mapping for 2-element buffers: t=1→1, t=2→2, t=3→1, t=4→2, ...
Used by `save_everystep=false` solver loops to alternate between two scratch slots.
"""
@inline _u_idx_pingpong(t) = 2 - t % 2

# =============================================================================
# Observation noise covariance
# =============================================================================

# Covariance matrix for Kalman filter and loglik computation.
# observables_noise must be an AbstractMatrix (e.g., Diagonal(d), Symmetric(H*H'), or Matrix).
make_observables_covariance_matrix(observables_noise::AbstractMatrix) = observables_noise
function make_observables_covariance_matrix(observables_noise::AbstractVector)
    return error(
        "observables_noise must be an AbstractMatrix (e.g., Diagonal(d)). " *
            "Got a Vector. Use Diagonal(d) to construct a diagonal covariance matrix."
    )
end

# =============================================================================
# Observation noise simulation (for DirectIteration without observables)
# =============================================================================

"""
    _add_observation_noise!!(z, F_chol, scratch)

Add observation noise to simulated observations using a pre-computed Cholesky factor.
`F_chol` is an upper-triangular Cholesky factor (R = U'U), so L = U'.
Bang-bang: works with both mutable (Vector) and immutable (SVector) observation elements.
"""
function _add_observation_noise!!(z, F_chol, scratch)
    M = size(F_chol, 1)
    @inbounds for t in eachindex(z)
        if !isnothing(z[t])
            noise = F_chol.L * randn(M)
            if ismutable(z[t])
                z[t] .+= noise
            else
                z[t] = z[t] + noise
            end
        end
    end
    return nothing
end

function _add_observation_noise!!(z::AbstractVector{<:Vector}, F_chol, scratch::Vector{Float64})
    L = F_chol.U'
    @inbounds for t in eachindex(z)
        # Match the Float64 draws and bulk RNG behavior of randn(length(scratch)).
        randn!(scratch)
        lmul!(L, scratch)
        z[t] .+= scratch
    end
    return nothing
end
