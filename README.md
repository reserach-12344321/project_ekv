# Project EKV

Fast Monte Carlo simulation of subthreshold transistor circuits on the CPU
([benchmark against SciPy](examples/benchmark_vs_scipy.ipynb)).

`project_ekv` integrates the deterministic dynamics of networks of subthreshold
MOSFETs and capacitors driven by piecewise-constant voltage
sources. It is built for studies that run the same circuit many times with
different parameters, such as device variation in low-voltage digital logic.
A C++ core does the integration and runs the simulations in parallel with OpenMP;
a Python front end describes the circuits and holds the results as NumPy arrays.

**To get started, work through the tutorial,
[`examples/tutorial.ipynb`](examples/tutorial.ipynb).** It covers the equations
and their units, building and simulating a circuit, batching, input schedules,
energy accounting, and a Monte Carlo study of an XOR gate built from NANDs.

- **Batched by broadcasting.** Any parameter (transistor strength and slope,
  capacitance, source voltage, initial state) can carry batch axes. They
  broadcast like NumPy arrays, and every combination is simulated in
  parallel.
- **Stiff and explicit solvers.** Rodas4, a Rosenbrock method with a
  block-triangular sparse LU (the default), and Dormand–Prince 5(4), both
  adaptive, with dense output at the requested save times. Float64 or float32.
- **Charge as the state.** Arbitrary capacitance matrices, including coupling
  between free nodes and to the sources.
- **Energy and charge accounting.** The energy and charge each voltage source
  delivers, over time or per input segment, including the instantaneous charge
  when an input steps.
- **One file per object.** Circuits (topology and parameter values separately),
  initial states, input schedules, save requests, solver settings and results
  can each be written to disk and read back.

## Installation

Requires Python 3.9 or later, NumPy, and a C++17 compiler. CMake, Ninja,
nanobind and scikit-build-core are fetched as build dependencies, and Eigen
and doctest are bundled, so the build needs nothing else. With an OpenMP-enabled
compiler, simulations run in parallel; without one, they run on one thread.

```bash
pip install git+https://github.com/reserach-12344321/project_ekv.git
```

or, from a checkout, `pip install .`.

The core is compiled with `-march=native`. If the machines that run the code
differ from the one that builds it (for example, cluster compute nodes),
choose a portable target:

```bash
pip install . -C cmake.define.EKV_MARCH=x86-64-v3
```

## Development

```bash
python -m venv .venv
.venv/bin/pip install numpy scipy pytest scikit-build-core nanobind cmake ninja
echo "$PWD/python" > "$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')/project_ekv_dev.pth"
export PATH=$PWD/.venv/bin:$PATH
cmake -S . -B build/dev -G Ninja -DEKV_DEV_INPLACE=ON -DPython_EXECUTABLE=$PWD/.venv/bin/python
cmake --build build/dev        # builds python/project_ekv/_core*.so, its type stub and the C++ tests
ctest --test-dir build/dev     # C++ tests
python -m pytest               # Python tests
```

The development build writes the compiled module into `python/project_ekv`,
and the `.pth` file puts `python/` on the path, so editing Python files needs
no reinstall and rebuilding the C++ is one command.

The tests check the solver against closed-form solutions of small circuits,
against an independent NumPy implementation of the equations integrated by
SciPy, and for consistency across batching, threading, precision and
solvers.

## Third-party code

- [Eigen](https://eigen.tuxfamily.org) 3.4.0 (MPL 2.0), in `cpp/third_party/Eigen`
- [doctest](https://github.com/doctest/doctest) 2.4.11 (MIT), in `cpp/third_party/doctest.h`

## License

MIT; see [LICENSE](LICENSE). The bundled third-party code keeps its own license.
