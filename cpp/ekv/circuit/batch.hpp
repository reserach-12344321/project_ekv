#pragma once
// Run a batch of independent simulations of one topology: OpenMP over
// simulations, one thread per simulation, per-thread workspaces and a
// per-thread cache of the last capacitance factorization.
//
// Each parameter kind is a contiguous (rows x count) table plus an index
// array mapping the flat simulation index to a row. Broadcasting is therefore
// entirely the caller's business (NumPy builds the index arrays), and a kind
// that does not vary costs one row.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef EKV_HAVE_OPENMP
#include <omp.h>
#endif

#include "ekv/circuit/capacitance.hpp"
#include "ekv/circuit/solve.hpp"
#include "ekv/circuit/system.hpp"
#include "ekv/circuit/topology.hpp"
#include "ekv/ode/types.hpp"

namespace ekv::circuit {

template <class T>
struct Table {
  const T* data = nullptr;          // rows x count, row-major
  const std::int64_t* row = nullptr;  // n_sims entries
  std::size_t count = 0;
  const T* at(std::size_t sim) const { return data + std::size_t(row[sim]) * count; }
};

// A schedule of n_segments consecutive segments with fixed regulated voltages
// each; boundaries has n_segments + 1 entries. The v_reg table has
// n_segments * n_reg columns (segment-major). Save times are the merged, sorted
// times of every recorder, each entry tagged with its recorder and its row in
// that recorder, and partitioned by segment: save_seg_start[k] ..
// save_seg_start[k+1] index the entries that belong to segment k (a save time
// on a boundary belongs to the segment that starts there). Charges are carried
// from one segment to the next, so the input steps conserve charge exactly.
template <class T>
struct BatchSpec {
  std::size_t n_sims = 0;
  Table<T> scale, n, capacitance, v_reg, q0;
  std::size_t n_segments = 1;
  const T* boundaries = nullptr;             // n_segments + 1
  const std::int64_t* save_seg_start = nullptr;  // n_segments + 1
  const T* save_times = nullptr;
  std::size_t n_save = 0;
  const std::int32_t* entry_recorder = nullptr;  // n_save
  const std::int64_t* entry_row = nullptr;       // n_save
  const std::int32_t* rec_nodes = nullptr;  // regulated nodes whose delivered charge is integrated (set_recorded)
  std::size_t n_rec = 0;
  ode::Options<T> opt;
  std::size_t dense_threshold = 32;
  int n_threads = 0;  // 0: OpenMP default
};

template <class T>
struct BatchOutput {
  const Recorder<T>* recorders = nullptr;  // n_recorders, each with its own output array
  std::size_t n_recorders = 0;
  T* final_charges = nullptr;  // n_sims x F
  std::int32_t* status = nullptr;
  std::int64_t* steps = nullptr;
  std::int64_t* rejected = nullptr;
  std::int64_t* rhs_calls = nullptr;
  double* t_reached = nullptr;
  std::int64_t n_factorizations = 0;  // total over threads (diagnostic)
};

template <class T>
void run_batch(const Topology& topo, const BatchSpec<T>& spec, BatchOutput<T>& out) {
  const std::size_t F = std::size_t(topo.n_free);
  std::int64_t total_factorizations = 0;

#ifdef EKV_HAVE_OPENMP
#pragma omp parallel num_threads(spec.n_threads > 0 ? spec.n_threads : omp_get_max_threads()) \
    reduction(+ : total_factorizations)
#endif
  {
    CapacitanceSolver<T> cap;
    CircuitSystem<T> sys(topo, cap);
    sys.set_dense_threshold(spec.dense_threshold);
    sys.set_recorded(spec.rec_nodes, spec.n_rec);
    ode::Workspace<T> ws;
    SegmentScratch<T> sc;
    std::vector<T> q_buf;
    std::int64_t cached_cap_row = -1;
    bool cached_ok = false;

#ifdef EKV_HAVE_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
    for (std::int64_t s = 0; s < std::int64_t(spec.n_sims); ++s) {
      const std::size_t sim = std::size_t(s);
      const std::int64_t cap_row = spec.capacitance.row[sim];
      if (cap_row != cached_cap_row) {
        cached_ok = cap.factorize(topo, spec.capacitance.at(sim), spec.dense_threshold);
        cached_cap_row = cap_row;
        ++total_factorizations;
      }
      ode::Stats<T> total;
      ode::Status status = ode::Status::ok;
      if (!cached_ok) {
        status = ode::Status::capacitance_error;
      } else {
        sys.set_parameters(spec.scale.at(sim), spec.n.at(sim));
        const std::size_t R = std::size_t(topo.n_reg);
        std::vector<T>& q = q_buf;
        q.assign(spec.q0.at(sim), spec.q0.at(sim) + F);
        T* q_final = out.final_charges + sim * F;
        for (std::size_t k = 0; k < spec.n_segments; ++k) {
          sys.set_regulated(spec.v_reg.at(sim) + k * R);
          const std::size_t a = std::size_t(spec.save_seg_start[k]), b = std::size_t(spec.save_seg_start[k + 1]);
          RecordTargets<T> targets;
          targets.recorders = out.recorders;
          targets.n_recorders = out.n_recorders;
          targets.entry_recorder = spec.entry_recorder + a;
          targets.entry_row = spec.entry_row + a;
          targets.sim = sim;
          targets.segment = k;
          ode::Stats<T> st;
          status = solve_segment<T>(sys, spec.boundaries[k], spec.boundaries[k + 1], q.data(), spec.save_times + a,
                                    b - a, targets, q_final, spec.v_reg.at(sim) + k * R,
                                    k ? spec.v_reg.at(sim) + (k - 1) * R : nullptr, spec.opt, st, ws, sc);
          total.steps += st.steps;
          total.rejected += st.rejected;
          total.rhs_calls += st.rhs_calls;
          total.t_reached = st.t_reached;
          if (status != ode::Status::ok) break;
          q.assign(q_final, q_final + F);
        }
      }
      const ode::Stats<T>& st = total;
      out.status[sim] = static_cast<std::int32_t>(status);
      out.steps[sim] = st.steps;
      out.rejected[sim] = st.rejected;
      out.rhs_calls[sim] = st.rhs_calls;
      out.t_reached[sim] = double(st.t_reached);
    }
  }
  out.n_factorizations = total_factorizations;
}

}  // namespace ekv::circuit
