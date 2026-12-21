#pragma once

/**
 * @file integrator.hpp
 * @brief ODE integrators for particle tracing (RK1/Euler and RK4).
 *
 * These are pure ODE integrators — no topological decisions are made here.
 * All floating-point math is confined to the continuous integration step,
 * consistent with the CLAUDE.md constraint (no floating-point logic in
 * topological decisions; no ExactPV1 Sturm sequences).
 */

#include <array>
#include <cmath>
#include <functional>
#include <vector>

namespace ftk2 {

/**
 * @brief State of a particle: position + time.
 */
template <typename T, int D>
struct ParticleState {
    std::array<T, D> x;   // position
    T t;                  // time

    ParticleState() : t(0) { x.fill(T(0)); }
    ParticleState(const std::array<T, D>& pos, T time) : x(pos), t(time) {}
};

/**
 * @brief Velocity field function: given position x and time t, returns velocity v.
 * @param x  position (D components)
 * @param t  time
 * @param v  output velocity (D components)
 */
template <typename T, int D>
using VelocityField = std::function<void(const std::array<T, D>& x, T t, std::array<T, D>& v)>;

/**
 * @brief RK1 (Explicit Euler) step: x_{n+1} = x_n + dt * v(x_n, t_n).
 */
template <typename Callable, typename T, int D>
inline void rk1_step(Callable&& vel,
                     const ParticleState<T, D>& state,
                     T dt,
                     ParticleState<T, D>& out) {
    std::array<T, D> k1;
    vel(state.x, state.t, k1);
    for (int d = 0; d < D; ++d) out.x[d] = state.x[d] + dt * k1[d];
    out.t = state.t + dt;
}

/**
 * @brief RK4 step: classical 4th-order Runge-Kutta.
 */
template <typename Callable, typename T, int D>
inline void rk4_step(Callable&& vel,
                     const ParticleState<T, D>& state,
                     T dt,
                     ParticleState<T, D>& out) {
    std::array<T, D> k1, k2, k3, k4;
    std::array<T, D> y2, y3, y4;

    // k1 = v(x_n, t_n)
    vel(state.x, state.t, k1);

    // k2 = v(x_n + dt/2 * k1, t_n + dt/2)
    for (int d = 0; d < D; ++d) y2[d] = state.x[d] + (dt / T(2)) * k1[d];
    vel(y2, state.t + dt / T(2), k2);

    // k3 = v(x_n + dt/2 * k2, t_n + dt/2)
    for (int d = 0; d < D; ++d) y3[d] = state.x[d] + (dt / T(2)) * k2[d];
    vel(y3, state.t + dt / T(2), k3);

    // k4 = v(x_n + dt * k3, t_n + dt)
    for (int d = 0; d < D; ++d) y4[d] = state.x[d] + dt * k3[d];
    vel(y4, state.t + dt, k4);

    // x_{n+1} = x_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    for (int d = 0; d < D; ++d) {
        out.x[d] = state.x[d] + (dt / T(6)) * (k1[d] + T(2) * k2[d] + T(2) * k3[d] + k4[d]);
    }
    out.t = state.t + dt;
}

/**
 * @brief Integrator type enum.
 */
enum class IntegratorType {
    RK1,   // Explicit Euler (1st order)
    RK4    // Classical Runge-Kutta (4th order)
};

/**
 * @brief Generic integrator step dispatcher.
 * Accepts any callable matching VelocityField signature.
 */
template <typename Callable, typename T, int D>
inline void integrate_step(Callable&& vel,
                           IntegratorType type,
                           const ParticleState<T, D>& state,
                           T dt,
                           ParticleState<T, D>& out) {
    if (type == IntegratorType::RK4) {
        rk4_step(vel, state, dt, out);
    } else {
        rk1_step(vel, state, dt, out);
    }
}

} // namespace ftk2
