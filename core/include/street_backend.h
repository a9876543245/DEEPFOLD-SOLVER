/**
 * @file street_backend.h
 * @brief The street kernel (cuda/street) as a solver backend for flops.
 *
 * GpuBackend stores one node per runout. The street kernel stores the betting
 * tree of a street once and the runouts as a dimension of its arrays, and
 * generates its device code for the spot, compiled at run time (NVRTC). Same
 * game, same CFR schedule, 16-bit state with random rounding; about a tenth
 * of the time per iteration and a sixth of the device memory.
 */

#pragma once

#include "solver_backend.h"

namespace deepsolver {

/// Planned on the host first, so the gates can price it before anything is
/// compiled or allocated.
class StreetBackend : public ISolverBackend {
public:
    uint64_t nodes = 0;              ///< of the enumerated tree it solves
    uint64_t state_bytes = 0;        ///< regrets and average strategies
    uint64_t device_bytes = 0;       ///< everything it allocates on the device
    uint64_t host_bytes = 0;         ///< at most: compiling, or what finalize() reads back
    double   compile_seconds = 0;    ///< estimate for this CPU, the first time (then cached)
    double   iteration_seconds = 0;  ///< estimate for this GPU

    /// Compiles the kernels and fills the device; throws when that fails.
    virtual void start() = 0;
};

/// The street kernel for this flop: exact suit isomorphism, the default CFR
/// schedule, no node locks (the caller checks these). Throws with the reason
/// when it cannot solve the spot on this computer.
std::unique_ptr<StreetBackend> plan_street_backend(const SolverConfig& config);

} // namespace deepsolver
