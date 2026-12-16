#pragma once
// One simulation, one segment of fixed regulated voltages, and the recorders
// that write what the simulation records.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ekv/circuit/system.hpp"
#include "ekv/ode/dopri5.hpp"
#include "ekv/ode/rodas4.hpp"

namespace ekv::circuit {

// What a recorder reads. Recorders fall into three categories:
//  - snapshots (voltage, charge): the state at an instant, read from the
//    integrator's dense output. They never affect the integration.
//  - integrals (source_charge, source_energy): quantities accumulated over
//    time. They need extra ODE states (CircuitSystem::set_recorded) under
//    error control, so a run that records one takes its own step sequence.
//    They are measured from just before the input switch that opens the
//    segment: the charge pushed through the capacitors by the switch itself
//    (CapacitanceSolver::step_charges) is included.
//  - events: the time at which something happens (a node crossing a level),
//    found by root-finding on the dense output. Not implemented yet.
enum class Quantity : std::int32_t {
  voltage = 0,        // free-node voltage
  charge = 1,         // free-node charge
  source_charge = 2,  // charge delivered into the circuit through a recorded regulated node
  source_energy = 3,  // energy delivered into the circuit through a recorded regulated node
};

inline bool is_integral(Quantity q) { return q == Quantity::source_charge || q == Quantity::source_energy; }

// One recording. Column c is the sum of the quantity over the entries
// index[column_start[c]] .. index[column_start[c + 1] - 1]: free-node indices
// for snapshots, positions in the recorded-node list (set_recorded) for
// integrals. A snapshot column usually holds one node; an integral column
// holds every node one voltage source regulates. Rows are save times, or,
// when per_segment is set, segments (read at each segment's end). The output
// array is n_sims x n_rows x n_columns.
template <class T>
struct Recorder {
  Quantity quantity = Quantity::voltage;
  bool per_segment = false;
  const std::int32_t* index = nullptr;
  const std::int64_t* column_start = nullptr;  // n_columns + 1
  std::size_t n_columns = 0;
  std::size_t n_rows = 0;
  T* out = nullptr;
};

// Where the save entries of one segment go: entry j (at save_times[j]) is row
// entry_row[j] of recorder entry_recorder[j], for simulation `sim`. Per-segment
// recorders get row `segment` at the segment's end. The save times of every
// recorder are merged into one sorted list, so no recorder's grid constrains
// another's and saving never touches the integrator.
template <class T>
struct RecordTargets {
  const Recorder<T>* recorders = nullptr;
  std::size_t n_recorders = 0;
  const std::int32_t* entry_recorder = nullptr;
  const std::int64_t* entry_row = nullptr;
  std::size_t sim = 0;
  std::size_t segment = 0;
};

// Scratch buffers reused across segments and simulations by one thread.
template <class T>
struct SegmentScratch {
  std::vector<T> v_free, plate, plate0, v_rec, q_rec, e_rec, y0, y_final;
  std::vector<T> dv_reg, dv_free, dq_reg, kick;
};

// The system must already have its parameters and regulated voltages set;
// `v_reg` is the same regulated-voltage vector (length n_reg), used for the
// energy of the recorded nodes. `v_reg_prev` is the previous segment's, or
// null when no switch opens this segment (the first one): the recorded
// charges then start at zero, otherwise at the charge the switch from
// v_reg_prev to v_reg pushed through the capacitors. Outputs of a failed
// segment are left untouched.
template <class T>
ode::Status solve_segment(CircuitSystem<T>& sys, T t0, T t1, const T* q0, const T* save_times,
                          std::size_t n_save, const RecordTargets<T>& targets, T* q_final, const T* v_reg,
                          const T* v_reg_prev,
                          const ode::Options<T>& opt, ode::Stats<T>& stats, ode::Workspace<T>& ws,
                          SegmentScratch<T>& sc) {
  const std::size_t F = sys.n_free();
  const std::size_t n_rec = sys.n_recorded();
  const std::size_t n = F + n_rec;
  const std::int32_t* rec_nodes = sys.recorded_nodes();
  sc.v_free.resize(F);
  sc.y0.assign(q0, q0 + F);
  sc.y0.resize(n, T(0));
  sc.y_final.resize(n);
  if (n_rec) {
    sc.plate.resize(sys.n_reg());
    sc.plate0.resize(n_rec);
    sc.v_rec.resize(n_rec);
    sc.q_rec.resize(n_rec);
    sc.e_rec.resize(n_rec);
    sys.voltages(q0, sc.v_free.data());
    sys.plate_term(sc.v_free.data(), sc.plate.data());
    for (std::size_t i = 0; i < n_rec; ++i) {
      sc.plate0[i] = sc.plate[rec_nodes[i]];
      sc.v_rec[i] = v_reg[rec_nodes[i]];
    }
    // The switch that opens this segment: the charge each recorded node
    // delivered in the instantaneous step from v_reg_prev to v_reg.
    sc.kick.assign(n_rec, T(0));
    if (v_reg_prev) {
      const std::size_t R = sys.n_reg();
      sc.dv_reg.resize(R);
      sc.dv_free.resize(F);
      sc.dq_reg.resize(R);
      for (std::size_t j = 0; j < R; ++j) sc.dv_reg[j] = v_reg[j] - v_reg_prev[j];
      sys.step_charges(sc.dv_reg.data(), sc.dv_free.data(), sc.dq_reg.data());
      for (std::size_t i = 0; i < n_rec; ++i) sc.kick[i] = sc.dq_reg[rec_nodes[i]];
    }
  }
  // Write row `row` of recorder r from state y. Charge delivered through
  // recorded node i since just before the switch that opened the segment:
  // the switch's charge + (plate term now - plate term after the switch)
  // - integrated transistor current into the node. Its energy is the
  // segment's voltage times that charge (the switch delivers at the new
  // voltage). A zero switch charge is not added, so circuits whose
  // capacitors touch no stepping source record bit for bit what they did
  // before switches were counted.
  auto write = [&](const Recorder<T>& r, std::size_t row, const T* y) {
    const T* src = y;
    if (r.quantity != Quantity::charge) sys.voltages(y, sc.v_free.data());
    if (r.quantity == Quantity::voltage) src = sc.v_free.data();
    if (is_integral(r.quantity)) {
      sys.plate_term(sc.v_free.data(), sc.plate.data());
      for (std::size_t i = 0; i < n_rec; ++i) {
        T q = (sc.plate[rec_nodes[i]] - sc.plate0[i]) - y[F + i];
        if (sc.kick[i] != T(0)) q += sc.kick[i];
        sc.q_rec[i] = q;
        sc.e_rec[i] = sc.v_rec[i] * q;
      }
      src = r.quantity == Quantity::source_charge ? sc.q_rec.data() : sc.e_rec.data();
    }
    T* dst = r.out + (targets.sim * r.n_rows + row) * r.n_columns;
    for (std::size_t c = 0; c < r.n_columns; ++c) {
      T s = T(0);
      for (std::int64_t k = r.column_start[c]; k < r.column_start[c + 1]; ++k) s += src[r.index[k]];
      dst[c] = s;
    }
  };
  auto sink = [&](std::size_t j, const T* y) {
    write(targets.recorders[targets.entry_recorder[j]], std::size_t(targets.entry_row[j]), y);
  };
  const ode::Status status = ode::integrate_any_sink<T, CircuitSystem<T>>(
      sys, t0, t1, sc.y0.data(), save_times, n_save, sink, sc.y_final.data(), opt, stats, ws);
  if (status != ode::Status::ok) return status;
  if (q_final) std::copy(sc.y_final.data(), sc.y_final.data() + F, q_final);
  for (std::size_t i = 0; i < targets.n_recorders; ++i) {
    const Recorder<T>& r = targets.recorders[i];
    if (r.per_segment) write(r, targets.segment, sc.y_final.data());
  }
  return status;
}

}  // namespace ekv::circuit
