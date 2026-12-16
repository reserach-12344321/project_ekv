// nanobind module `project_ekv._core`.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include "ekv/circuit/batch.hpp"
#include "ekv/circuit/capacitance.hpp"
#include "ekv/circuit/solve.hpp"
#include "ekv/circuit/system.hpp"
#include "ekv/circuit/topology.hpp"
#include "ekv/ode/dopri5.hpp"
#include "ekv/version.hpp"

#ifdef EKV_HAVE_OPENMP
#include <omp.h>
#endif

namespace nb = nanobind;
using namespace nb::literals;

namespace {

template <class T>
using Vec1 = nb::ndarray<const T, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

// Allocate an owned NumPy array and return (pointer, ndarray).
template <class T, std::size_t... Dims>
struct Owned {
  T* data;
  nb::ndarray<nb::numpy, T, nb::ndim<sizeof...(Dims)>> array;
};

template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> make_array_1d(std::size_t n, T** ptr) {
  T* p = new T[n]();
  nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<T*>(q); });
  *ptr = p;
  return nb::ndarray<nb::numpy, T, nb::ndim<1>>(p, {n}, owner);
}

template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<2>> make_array_2d(std::size_t a, std::size_t b, T** ptr) {
  T* p = new T[a * b]();
  nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<T*>(q); });
  *ptr = p;
  return nb::ndarray<nb::numpy, T, nb::ndim<2>>(p, {a, b}, owner);
}

template <class T>
void check_len(const Vec1<T>& v, std::size_t n, const char* what) {
  if (v.shape(0) != n) {
    throw std::invalid_argument(std::string(what) + ": expected length " + std::to_string(n) + ", got " +
                                std::to_string(v.shape(0)));
  }
}

// ---------------------------------------------------------------------------
// Integrate an ODE whose right-hand side is a Python callable f(t, y) -> array,
// optionally with a dense Jacobian callable jac(t, y) -> (n, n) array for the
// stiff solver. Slow (one Python call per evaluation) but exact w.r.t. the C++
// drivers; used by the Python-side integrator tests.
template <class T>
struct CallableSystem {
  std::size_t n;
  nb::callable f;
  nb::object jac;
  using Dense = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
  Dense w;
  Eigen::PartialPivLU<Dense> lu;

  std::size_t size() const { return n; }
  void rhs(T t, const T* y, T* dydt) {
    nb::ndarray<nb::numpy, const T, nb::ndim<1>> yv(y, {n}, nb::handle());
    nb::object out = f(t, yv);
    auto arr = nb::cast<nb::ndarray<const T, nb::ndim<1>, nb::c_contig>>(out);
    if (arr.shape(0) != n) throw std::runtime_error("rhs returned an array of the wrong length");
    std::memcpy(dydt, arr.data(), n * sizeof(T));
  }
  bool factorize_w(T inv_hg, const T* y) {
    if (jac.is_none()) throw std::runtime_error("solver rodas4 needs a jac callable");
    nb::ndarray<nb::numpy, const T, nb::ndim<1>> yv(y, {n}, nb::handle());
    nb::object out = jac(T(0), yv);
    auto arr = nb::cast<nb::ndarray<const T, nb::ndim<2>, nb::c_contig>>(out);
    if (arr.shape(0) != n || arr.shape(1) != n) throw std::runtime_error("jac must return an (n, n) array");
    w = Dense::Identity(Eigen::Index(n), Eigen::Index(n)) * inv_hg;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) w(Eigen::Index(i), Eigen::Index(j)) -= arr(i, j);
    if (!w.allFinite()) return false;
    lu.compute(w);
    return true;
  }
  void solve_w(const T* r, T* u) {
    Eigen::Map<const Vec> rv(r, Eigen::Index(n));
    Eigen::Map<Vec> uv(u, Eigen::Index(n));
    uv = lu.solve(rv);
  }
};

template <class T>
nb::dict integrate_callable(nb::callable f, nb::object jac, int solver, T t0, T t1, Vec1<T> y0, Vec1<T> save_times,
                            T rtol, T atol, T dt0, T fixed_dt, T max_dt, std::int64_t max_steps) {
  const std::size_t n = y0.shape(0);
  const std::size_t n_save = save_times.shape(0);
  CallableSystem<T> sys{n, f, jac, {}, {}};
  ekv::ode::Options<T> opt;
  opt.solver = static_cast<ekv::ode::Solver>(solver);
  opt.rtol = rtol;
  opt.atol = atol;
  opt.dt0 = dt0;
  opt.fixed_dt = fixed_dt;
  opt.max_dt = max_dt;
  opt.max_steps = max_steps;
  ekv::ode::Stats<T> st;
  ekv::ode::Workspace<T> ws;
  T *ys, *yf;
  auto ys_arr = make_array_2d<T>(n_save, n, &ys);
  auto yf_arr = make_array_1d<T>(n, &yf);
  auto sink = [&](std::size_t j, const T* y) {
    T* out = ys + j * n;
    for (std::size_t i = 0; i < n; ++i) out[i] = y[i];
  };
  ekv::ode::Status status = ekv::ode::integrate_any_sink<T, CallableSystem<T>>(sys, t0, t1, y0.data(), save_times.data(),
                                                                                n_save, sink, yf, opt, st, ws);
  nb::dict result;
  result["status"] = static_cast<int>(status);
  result["ys"] = ys_arr;
  result["y_final"] = yf_arr;
  result["steps"] = st.steps;
  result["rejected"] = st.rejected;
  result["rhs_calls"] = st.rhs_calls;
  result["t_reached"] = st.t_reached;
  return result;
}

// ---------------------------------------------------------------------------
// One compiled topology with a factorized capacitance matrix, parameters and
// regulated voltages: the object Python drives for single simulations.
template <class T>
class Core {
 public:
  Core(std::int32_t n_free, std::int32_t n_reg, nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> terminals,
       nb::ndarray<const std::int8_t, nb::ndim<1>, nb::c_contig> polarity,
       nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> cap_nodes) {
    topo_.n_free = n_free;
    topo_.n_reg = n_reg;
    if (terminals.shape(1) != 4) throw std::invalid_argument("terminals must be (T, 4)");
    if (cap_nodes.shape(1) != 2) throw std::invalid_argument("cap_nodes must be (K, 2)");
    topo_.terminals.assign(terminals.data(), terminals.data() + terminals.shape(0) * 4);
    topo_.polarity.assign(polarity.data(), polarity.data() + polarity.shape(0));
    topo_.cap_nodes.assign(cap_nodes.data(), cap_nodes.data() + cap_nodes.shape(0) * 2);
    topo_.validate();
    sys_ = std::make_unique<ekv::circuit::CircuitSystem<T>>(topo_, cap_);
  }

  std::size_t n_free() const { return std::size_t(topo_.n_free); }
  std::size_t n_reg() const { return std::size_t(topo_.n_reg); }
  std::size_t n_nodes() const { return topo_.n_nodes(); }
  std::size_t n_transistors() const { return topo_.n_transistors(); }
  std::size_t n_capacitors() const { return topo_.n_capacitors(); }

  // Which factorization the Rosenbrock W gets on this topology ("btf", "dense" or "sparse"), and
  // whether the unit-slope transistor kernel is active (every n == 1).
  std::string w_solver() { return sys_->w_solver(); }
  bool unit_slope_kernel() const { return sys_->unit_slope_kernel(); }

  // Returns an empty string on success, else the reason C_ff is unusable.
  std::string set_capacitance(Vec1<T> cap, std::size_t dense_threshold) {
    check_len(cap, n_capacitors(), "capacitance");
    sys_->set_dense_threshold(dense_threshold);
    if (!cap_.factorize(topo_, cap.data(), dense_threshold)) {
      factorized_ = false;
      return cap_.error();
    }
    factorized_ = true;
    if (have_reg_) sys_->set_regulated(v_reg_.data());  // C_fr changed
    return std::string();
  }

  std::string capacitance_mode() const {
    switch (cap_.mode()) {
      case ekv::circuit::CapacitanceSolver<T>::Mode::diagonal: return "diagonal";
      case ekv::circuit::CapacitanceSolver<T>::Mode::dense: return "dense";
      case ekv::circuit::CapacitanceSolver<T>::Mode::sparse: return "sparse";
      default: return "none";
    }
  }

  void set_parameters(Vec1<T> scale, Vec1<T> n) {
    check_len(scale, n_transistors(), "scale");
    check_len(n, n_transistors(), "n");
    sys_->set_parameters(scale.data(), n.data());
  }

  // Record the transistor current into these regulated nodes (indices into the
  // regulated ordering) as extra state components; rhs and solve_w then work on
  // n_free + len(nodes) entries.
  void set_recorded(nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig> nodes) {
    for (std::size_t i = 0; i < nodes.shape(0); ++i) {
      if (nodes(i) < 0 || std::size_t(nodes(i)) >= n_reg()) throw std::invalid_argument("recorded node index out of range");
    }
    sys_->set_recorded(nodes.data(), nodes.shape(0));
  }

  std::size_t size() const { return sys_->size(); }

  void set_regulated(Vec1<T> v_reg) {
    check_len(v_reg, n_reg(), "regulated voltages");
    v_reg_.assign(v_reg.data(), v_reg.data() + v_reg.shape(0));
    have_reg_ = true;
    require_ready();
    sys_->set_regulated(v_reg_.data());
  }

  nb::ndarray<nb::numpy, T, nb::ndim<1>> rhs(Vec1<T> q) {
    require_ready();
    check_len(q, size(), "state");
    T* out;
    auto arr = make_array_1d<T>(size(), &out);
    sys_->rhs(T(0), q.data(), out);
    return arr;
  }

  // Plate term of every regulated node for the given free voltages (length n_reg).
  nb::ndarray<nb::numpy, T, nb::ndim<1>> plate_term(Vec1<T> v_free) {
    require_ready();
    check_len(v_free, n_free(), "free voltages");
    T* out;
    auto arr = make_array_1d<T>(n_reg(), &out);
    sys_->plate_term(v_free.data(), out);
    return arr;
  }
  // The charge each regulated node delivers in an instantaneous step dv_reg of the regulated voltages.
  nb::ndarray<nb::numpy, T, nb::ndim<1>> step_charges(Vec1<T> dv_reg) {
    if (!factorized_) throw std::runtime_error("capacitance matrix not set (call set_capacitance first)");
    check_len(dv_reg, n_reg(), "dv_reg");
    std::vector<T> dv_free(n_free());
    T* out;
    auto arr = make_array_1d<T>(n_reg(), &out);
    sys_->step_charges(dv_reg.data(), dv_free.data(), out);
    return arr;
  }


  nb::ndarray<nb::numpy, T, nb::ndim<1>> voltages(Vec1<T> q) {
    require_ready();
    check_len(q, n_free(), "charges");
    T* out;
    auto arr = make_array_1d<T>(n_free(), &out);
    sys_->voltages(q.data(), out);
    return arr;
  }

  nb::ndarray<nb::numpy, T, nb::ndim<1>> charges(Vec1<T> v_free) {
    require_ready();
    check_len(v_free, n_free(), "free voltages");
    T* out;
    auto arr = make_array_1d<T>(n_free(), &out);
    sys_->charges(v_free.data(), out);
    return arr;
  }

  nb::ndarray<nb::numpy, T, nb::ndim<1>> node_currents(Vec1<T> v_free) {
    require_ready();
    check_len(v_free, n_free(), "free voltages");
    T* out;
    auto arr = make_array_1d<T>(n_nodes(), &out);
    sys_->node_currents(v_free.data(), out);
    return arr;
  }

  nb::ndarray<nb::numpy, T, nb::ndim<1>> transistor_currents(Vec1<T> v_all) {
    check_len(v_all, n_nodes(), "node voltages");
    T* out;
    auto arr = make_array_1d<T>(n_transistors(), &out);
    sys_->transistor_currents(v_all.data(), out);
    return arr;
  }

  // u = W^{-1} r with W = inv_h_gamma I - J(q): exposes the stiff-solver linear algebra for tests.
  nb::ndarray<nb::numpy, T, nb::ndim<1>> solve_w(T inv_h_gamma, Vec1<T> q, Vec1<T> r) {
    require_ready();
    check_len(q, size(), "state");
    check_len(r, size(), "rhs");
    if (!sys_->factorize_w(inv_h_gamma, q.data())) throw std::runtime_error("W factorization failed");
    T* out;
    auto arr = make_array_1d<T>(size(), &out);
    sys_->solve_w(r.data(), out);
    return arr;
  }

  nb::dict solve(Vec1<T> q0, T t0, T t1, Vec1<T> save_times,
                 nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig> save_nodes, bool save_charges,
                 bool save_voltages, int solver, T rtol, T atol, T dt0, T max_dt, std::int64_t max_steps) {
    require_ready();
    check_len(q0, n_free(), "initial charges");
    if (sys_->n_recorded()) throw std::runtime_error("solve() records no sources; call set_recorded with an empty list first");
    const std::size_t n_save = save_times.shape(0);
    const std::size_t n_saved = save_nodes.shape(0);
    for (std::size_t k = 0; k < n_saved; ++k) {
      if (save_nodes(k) < 0 || std::size_t(save_nodes(k)) >= n_free()) throw std::invalid_argument("save node index out of range");
    }
    ekv::ode::Options<T> opt;
    opt.solver = static_cast<ekv::ode::Solver>(solver);
    opt.rtol = rtol;
    opt.atol = atol;
    opt.dt0 = dt0;
    opt.max_dt = max_dt;
    opt.max_steps = max_steps;
    // a charge and/or a voltage recorder, one column per save node, rows at every save time
    std::vector<std::int64_t> column_start(n_saved + 1);
    for (std::size_t k = 0; k <= n_saved; ++k) column_start[k] = std::int64_t(k);
    std::vector<ekv::circuit::Recorder<T>> recorders;
    nb::dict result;
    for (int which = 0; which < 2; ++which) {
      if (!(which == 0 ? save_charges : save_voltages)) continue;
      ekv::circuit::Recorder<T> r;
      r.quantity = which == 0 ? ekv::circuit::Quantity::charge : ekv::circuit::Quantity::voltage;
      r.index = save_nodes.data();
      r.column_start = column_start.data();
      r.n_columns = n_saved;
      r.n_rows = n_save;
      result[which == 0 ? "charges" : "voltages"] = make_array_2d<T>(n_save, n_saved, &r.out);
      recorders.push_back(r);
    }
    // every save time once per recorder, in time order
    std::vector<T> times;
    std::vector<std::int32_t> entry_recorder;
    std::vector<std::int64_t> entry_row;
    for (std::size_t j = 0; j < n_save; ++j) {
      for (std::size_t g = 0; g < recorders.size(); ++g) {
        times.push_back(save_times(j));
        entry_recorder.push_back(std::int32_t(g));
        entry_row.push_back(std::int64_t(j));
      }
    }
    ekv::circuit::RecordTargets<T> targets;
    targets.recorders = recorders.data();
    targets.n_recorders = recorders.size();
    targets.entry_recorder = entry_recorder.data();
    targets.entry_row = entry_row.data();
    T* q_final;
    result["final_charges"] = make_array_1d<T>(n_free(), &q_final);
    ekv::ode::Stats<T> st;
    ekv::ode::Status status;
    {
      nb::gil_scoped_release release;
      status = ekv::circuit::solve_segment<T>(*sys_, t0, t1, q0.data(), times.data(), times.size(), targets, q_final,
                                              v_reg_.data(), nullptr, opt, st, ws_, sc_);
    }
    result["status"] = static_cast<int>(status);
    result["steps"] = st.steps;
    result["rejected"] = st.rejected;
    result["rhs_calls"] = st.rhs_calls;
    result["t_reached"] = st.t_reached;
    return result;
  }

 private:
  void require_ready() const {
    if (!factorized_) throw std::runtime_error("capacitance matrix not set (call set_capacitance first)");
    if (!have_reg_) throw std::runtime_error("regulated voltages not set (call set_regulated first)");
  }

  ekv::circuit::Topology topo_;
  ekv::circuit::CapacitanceSolver<T> cap_;
  std::unique_ptr<ekv::circuit::CircuitSystem<T>> sys_;
  std::vector<T> v_reg_;
  ekv::circuit::SegmentScratch<T> sc_;
  ekv::ode::Workspace<T> ws_;
  bool factorized_ = false;
  bool have_reg_ = false;
};


// ---------------------------------------------------------------------------
// Batch of simulations. Each kind: a (rows, count) table plus an (n_sims,) row index.
template <class T>
using Table2 = nb::ndarray<const T, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using Index1 = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

template <class T>
ekv::circuit::Table<T> make_table(const Table2<T>& data, const Index1& row, std::size_t n_sims, std::size_t count,
                                  const char* what) {
  if (data.shape(1) != count)
    throw std::invalid_argument(std::string(what) + ": table must have " + std::to_string(count) + " columns");
  if (row.shape(0) != n_sims) throw std::invalid_argument(std::string(what) + ": row index must have n_sims entries");
  for (std::size_t i = 0; i < n_sims; ++i) {
    if (row(i) < 0 || std::size_t(row(i)) >= data.shape(0))
      throw std::invalid_argument(std::string(what) + ": row index out of range");
  }
  ekv::circuit::Table<T> t;
  t.data = data.data();
  t.row = row.data();
  t.count = count;
  return t;
}

// One recorder as Python describes it: (quantity, per_segment, index, column_start, n_rows); see
// ekv::circuit::Recorder.
using IndexI32 = nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using RecorderArgs = std::tuple<int, bool, IndexI32, Index1, std::size_t>;

template <class T>
nb::dict run_batch(std::int32_t n_free, std::int32_t n_reg,
                   nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> terminals,
                   nb::ndarray<const std::int8_t, nb::ndim<1>, nb::c_contig> polarity,
                   nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig> cap_nodes,
                   Table2<T> scale, Index1 scale_row, Table2<T> n, Index1 n_row, Table2<T> capacitance, Index1 cap_row,
                   Table2<T> v_reg, Index1 v_reg_row, Table2<T> q0, Index1 q0_row, Vec1<T> boundaries,
                   Vec1<T> save_times, Index1 save_seg_start,
                   nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig> entry_recorder, Index1 entry_row,
                   const std::vector<RecorderArgs>& recorders,
                   nb::ndarray<const std::int32_t, nb::ndim<1>, nb::c_contig> rec_nodes,
                   int solver, T rtol, T atol, T dt0, T max_dt, std::int64_t max_steps,
                   std::size_t dense_threshold, int n_threads) {
  ekv::circuit::Topology topo;
  topo.n_free = n_free;
  topo.n_reg = n_reg;
  if (terminals.shape(1) != 4) throw std::invalid_argument("terminals must be (T, 4)");
  if (cap_nodes.shape(1) != 2) throw std::invalid_argument("cap_nodes must be (K, 2)");
  topo.terminals.assign(terminals.data(), terminals.data() + terminals.shape(0) * 4);
  topo.polarity.assign(polarity.data(), polarity.data() + polarity.shape(0));
  topo.cap_nodes.assign(cap_nodes.data(), cap_nodes.data() + cap_nodes.shape(0) * 2);
  topo.validate();

  const std::size_t n_sims = scale_row.shape(0);
  const std::size_t F = std::size_t(n_free);
  ekv::circuit::BatchSpec<T> spec;
  spec.n_sims = n_sims;
  spec.scale = make_table<T>(scale, scale_row, n_sims, topo.n_transistors(), "scale");
  spec.n = make_table<T>(n, n_row, n_sims, topo.n_transistors(), "n");
  spec.capacitance = make_table<T>(capacitance, cap_row, n_sims, topo.n_capacitors(), "capacitance");
  if (boundaries.shape(0) < 2) throw std::invalid_argument("boundaries must have at least two entries");
  const std::size_t K = boundaries.shape(0) - 1;
  for (std::size_t k = 0; k < K; ++k) {
    if (!(boundaries(k + 1) >= boundaries(k))) throw std::invalid_argument("boundaries must be non-decreasing");
  }
  if (save_seg_start.shape(0) != K + 1) throw std::invalid_argument("save_seg_start must have n_segments + 1 entries");
  for (std::size_t k = 0; k < K; ++k) {
    if (save_seg_start(k) > save_seg_start(k + 1)) throw std::invalid_argument("save_seg_start must be non-decreasing");
  }
  if (save_seg_start(0) != 0 || std::size_t(save_seg_start(K)) != save_times.shape(0))
    throw std::invalid_argument("save_seg_start must partition the save times");
  spec.v_reg = make_table<T>(v_reg, v_reg_row, n_sims, K * std::size_t(n_reg), "regulated voltages");
  spec.q0 = make_table<T>(q0, q0_row, n_sims, F, "initial charges");
  spec.n_segments = K;
  spec.boundaries = boundaries.data();
  spec.save_seg_start = save_seg_start.data();
  spec.save_times = save_times.data();
  spec.n_save = save_times.shape(0);
  spec.rec_nodes = rec_nodes.data();
  spec.n_rec = rec_nodes.shape(0);
  for (std::size_t k = 0; k < spec.n_rec; ++k) {
    if (rec_nodes(k) < 0 || rec_nodes(k) >= n_reg) throw std::invalid_argument("recorded node index out of range");
  }
  // recorders: validated here, output arrays allocated below
  const std::size_t n_recorders = recorders.size();
  std::vector<ekv::circuit::Recorder<T>> recs(n_recorders);
  for (std::size_t g = 0; g < n_recorders; ++g) {
    const auto& [quantity, per_segment, index, column_start, n_rows] = recorders[g];
    if (quantity < 0 || quantity > 3) throw std::invalid_argument("recorder quantity out of range");
    ekv::circuit::Recorder<T>& r = recs[g];
    r.quantity = static_cast<ekv::circuit::Quantity>(quantity);
    r.per_segment = per_segment;
    r.index = index.data();
    r.column_start = column_start.data();
    if (column_start.shape(0) < 1) throw std::invalid_argument("recorder column_start must have n_columns + 1 entries");
    r.n_columns = column_start.shape(0) - 1;
    r.n_rows = per_segment ? K : n_rows;
    if (per_segment && n_rows != K) throw std::invalid_argument("a per-segment recorder must have one row per segment");
    if (column_start(0) != 0 || std::size_t(column_start(r.n_columns)) != index.shape(0))
      throw std::invalid_argument("recorder column_start must partition its index");
    for (std::size_t c = 0; c < r.n_columns; ++c) {
      if (column_start(c + 1) < column_start(c)) throw std::invalid_argument("recorder column_start must be non-decreasing");
    }
    const std::size_t bound = ekv::circuit::is_integral(r.quantity) ? spec.n_rec : F;
    for (std::size_t k = 0; k < index.shape(0); ++k) {
      if (index(k) < 0 || std::size_t(index(k)) >= bound) throw std::invalid_argument("recorder index out of range");
    }
  }
  if (entry_recorder.shape(0) != spec.n_save || entry_row.shape(0) != spec.n_save)
    throw std::invalid_argument("entry_recorder and entry_row must have one entry per save time");
  for (std::size_t j = 0; j < spec.n_save; ++j) {
    const std::int32_t g = entry_recorder(j);
    if (g < 0 || std::size_t(g) >= n_recorders || recs[g].per_segment) throw std::invalid_argument("save entry recorder out of range");
    if (entry_row(j) < 0 || std::size_t(entry_row(j)) >= recs[g].n_rows) throw std::invalid_argument("save entry row out of range");
  }
  spec.entry_recorder = entry_recorder.data();
  spec.entry_row = entry_row.data();
  spec.opt.solver = static_cast<ekv::ode::Solver>(solver);
  spec.opt.rtol = rtol;
  spec.opt.atol = atol;
  spec.opt.dt0 = dt0;
  spec.opt.max_dt = max_dt;
  spec.opt.max_steps = max_steps;
  spec.dense_threshold = dense_threshold;
  spec.n_threads = n_threads;

  ekv::circuit::BatchOutput<T> out;
  nb::dict result;
  auto make3 = [&](std::size_t mid, std::size_t last, T** ptr) {
    T* p = new T[std::max<std::size_t>(1, n_sims * mid * last)]();
    nb::capsule owner(p, [](void* q) noexcept { delete[] static_cast<T*>(q); });
    *ptr = p;
    return nb::ndarray<nb::numpy, T, nb::ndim<3>>(p, {n_sims, mid, last}, owner);
  };
  nb::list recorded;
  for (auto& r : recs) recorded.append(make3(r.n_rows, r.n_columns, &r.out));
  out.recorders = recs.data();
  out.n_recorders = n_recorders;
  result["recorded"] = recorded;
  result["final_charges"] = make_array_2d<T>(n_sims, F, &out.final_charges);
  result["status"] = make_array_1d<std::int32_t>(n_sims, &out.status);
  result["steps"] = make_array_1d<std::int64_t>(n_sims, &out.steps);
  result["rejected"] = make_array_1d<std::int64_t>(n_sims, &out.rejected);
  result["rhs_calls"] = make_array_1d<std::int64_t>(n_sims, &out.rhs_calls);
  result["t_reached"] = make_array_1d<double>(n_sims, &out.t_reached);
  {
    nb::gil_scoped_release release;
    ekv::circuit::run_batch<T>(topo, spec, out);
  }
  result["n_factorizations"] = out.n_factorizations;
  return result;
}

template <class T>
void bind_run_batch(nb::module_& m, const char* name) {
  m.def(name, &run_batch<T>, "n_free"_a, "n_reg"_a, "terminals"_a, "polarity"_a, "cap_nodes"_a, "scale"_a,
        "scale_row"_a, "n"_a, "n_row"_a, "capacitance"_a, "cap_row"_a, "v_reg"_a, "v_reg_row"_a, "q0"_a, "q0_row"_a,
        "boundaries"_a, "save_times"_a, "save_seg_start"_a, "entry_recorder"_a, "entry_row"_a, "recorders"_a,
        "rec_nodes"_a, "solver"_a, "rtol"_a, "atol"_a, "dt0"_a, "max_dt"_a, "max_steps"_a, "dense_threshold"_a,
        "n_threads"_a);
}

template <class T>
void bind_core(nb::module_& m, const char* name) {
  nb::class_<Core<T>>(m, name)
      .def(nb::init<std::int32_t, std::int32_t, nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig>,
                    nb::ndarray<const std::int8_t, nb::ndim<1>, nb::c_contig>,
                    nb::ndarray<const std::int32_t, nb::ndim<2>, nb::c_contig>>(),
           "n_free"_a, "n_reg"_a, "terminals"_a, "polarity"_a, "cap_nodes"_a)
      .def_prop_ro("n_free", &Core<T>::n_free)
      .def_prop_ro("n_reg", &Core<T>::n_reg)
      .def_prop_ro("n_transistors", &Core<T>::n_transistors)
      .def_prop_ro("n_capacitors", &Core<T>::n_capacitors)
      .def("set_capacitance", &Core<T>::set_capacitance, "capacitance"_a, "dense_threshold"_a = 32)
      .def("capacitance_mode", &Core<T>::capacitance_mode)
      .def("set_parameters", &Core<T>::set_parameters, "scale"_a, "n"_a)
      .def("set_recorded", &Core<T>::set_recorded, "nodes"_a)
      .def("w_solver", &Core<T>::w_solver)
      .def("unit_slope_kernel", &Core<T>::unit_slope_kernel)
      .def_prop_ro("size", &Core<T>::size)
      .def("plate_term", &Core<T>::plate_term, "v_free"_a)
      .def("step_charges", &Core<T>::step_charges, "dv_reg"_a)
      .def("set_regulated", &Core<T>::set_regulated, "v_reg"_a)
      .def("rhs", &Core<T>::rhs, "q"_a)
      .def("voltages", &Core<T>::voltages, "q"_a)
      .def("charges", &Core<T>::charges, "v_free"_a)
      .def("node_currents", &Core<T>::node_currents, "v_free"_a)
      .def("transistor_currents", &Core<T>::transistor_currents, "v_all"_a)
      .def("solve_w", &Core<T>::solve_w, "inv_h_gamma"_a, "q"_a, "r"_a)
      .def("solve", &Core<T>::solve, "q0"_a, "t0"_a, "t1"_a, "save_times"_a, "save_nodes"_a, "save_charges"_a,
           "save_voltages"_a, "solver"_a, "rtol"_a, "atol"_a, "dt0"_a, "max_dt"_a, "max_steps"_a);
}

}  // namespace

NB_MODULE(_core, m) {
  m.doc() = "project_ekv compiled core";
  m.def("version", []() { return std::string(ekv::version); });
  m.def("has_openmp", []() {
#ifdef EKV_HAVE_OPENMP
    return true;
#else
    return false;
#endif
  });

  nb::enum_<ekv::ode::Solver>(m, "Solver", nb::is_arithmetic())
      .value("dopri5", ekv::ode::Solver::dopri5)
      .value("rodas4", ekv::ode::Solver::rodas4);

  nb::enum_<ekv::ode::Status>(m, "Status", nb::is_arithmetic())
      .value("ok", ekv::ode::Status::ok)
      .value("max_steps", ekv::ode::Status::max_steps)
      .value("step_underflow", ekv::ode::Status::step_underflow)
      .value("non_finite", ekv::ode::Status::non_finite)
      .value("invalid_input", ekv::ode::Status::invalid_input)
      .value("capacitance_error", ekv::ode::Status::capacitance_error);

  m.def("integrate_callable_f64", &integrate_callable<double>, "f"_a, "jac"_a.none(), "solver"_a, "t0"_a, "t1"_a, "y0"_a,
        "save_times"_a, "rtol"_a, "atol"_a, "dt0"_a, "fixed_dt"_a, "max_dt"_a, "max_steps"_a);
  m.def("integrate_callable_f32", &integrate_callable<float>, "f"_a, "jac"_a.none(), "solver"_a, "t0"_a, "t1"_a, "y0"_a,
        "save_times"_a, "rtol"_a, "atol"_a, "dt0"_a, "fixed_dt"_a, "max_dt"_a, "max_steps"_a);

  bind_core<double>(m, "CoreF64");
  bind_core<float>(m, "CoreF32");

  bind_run_batch<double>(m, "run_batch_f64");
  bind_run_batch<float>(m, "run_batch_f32");
  m.def("max_threads", []() {
#ifdef EKV_HAVE_OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
  });
}
