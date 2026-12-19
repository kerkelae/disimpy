# Plan for v0.4.0

Status: Phase 6. Phase 6 waits for the owner. Base branch: `release/v0.4.0`.
Updated: 19 December 2026.

## Goals

- Make Disimpy easy to install with pip on Linux. Support Windows if possible.
- Use current CUDA, Python, packaging, and GitHub practices.
- Make the simulator faster and able to use much larger meshes. Keep FP64.
- Make the code, documentation, and terms consistent with `AGENTS.md`.
- Keep the public API similar. Permit breaking changes that have a
  justification.

## Decisions

- CUDA backend: Numba-CUDA-MLIR, with `cu12` and `cu13` extras. Numba-CUDA is
  in maintenance mode, and NVIDIA recommends Numba-CUDA-MLIR. The CUDA
  toolkit comes from pip wheels, so users need only an NVIDIA driver. Wheels
  are available for Linux and Windows (x86-64 and ARM64) and CPython 3.11 to
  3.15.
- Python: `>=3.11` without an upper limit.
- Precision: FP64 for all computations.
- Runtime dependencies: NumPy and Numba-CUDA-MLIR. Matplotlib becomes the
  optional `plot` extra.
- Tests: all tests run locally on a physical GPU before a merge. CI runs the
  linter and installs the wheel with each CUDA extra.
- Trajectories: one `.npy` file with shape `(n_t, n_walkers, 3)`, written
  in chunks with `numpy.lib.format.open_memmap`. This replaces the text file.
- Seeded results can change if they are correct.
- Releases: the owner publishes a GitHub release with the tag `vX.Y.Z` on
  `main` and concise release notes. GitHub Actions builds the sdist and the
  wheel and publishes them with PyPI trusted publishing. A pre-release goes to
  TestPyPI only. `RELEASING.md` gives the steps.
- Sources: the `dev` branch and pull request #40 are references only. Review
  each part before you use it. Do not merge these branches.

## Method

Do each work item in this sequence:

1. Requirements: state what the item must do and how the current code works.
2. Research: examine the standard methods and their limits.
3. Decision: select the simplest correct method. Record the reason.
4. Implementation: make the smallest change that completes the item.
5. Verification: add or update tests. Do a numerical check. For performance,
   measure before and after the change on the same GPU.
6. Evidence: record the result in one or two lines below the item.

## Phases

### 0. Baseline

- [x] Make a Numba-CUDA-MLIR environment for the RTX 5070 Laptop GPU (compute
  capability 12.0). Record the GPU, driver, CUDA, Python, and package
  versions.
  - Evidence: driver 595.99.02 (CUDA 13.2), 12 GB. Conda env `disimpy`:
    Python 3.15.2, NumPy 2.5.5, numba-cuda-mlir 0.6.1 with `cu13`
    (cuda-toolkit 13.5.1). Baseline env `disimpy-baseline`: Python 3.12.16,
    NumPy 2.2.6, Numba 0.68.1, numba-cuda 0.30.4 with `cu12` (cuda-toolkit
    12.9.2).
  - Evidence: the built-in Numba CUDA target cannot use the `cu13` wheels.
    NVVM 13.5 makes PTX 9.5, and driver 595 accepts PTX 9.2 or lower.
    Numba-CUDA-MLIR has no such problem.
- [x] Find out if Numba-CUDA-MLIR has a CPU simulator and if its `random`
  module is deprecated. Make sure that local arrays, device functions,
  streams, and atomics work as in Numba-CUDA.
  - Evidence: there is no CPU simulator. `cuda.random` is not supported: its
    functions are plain Python and do not compile in a kernel ("Untyped
    global name"). FP64 local arrays, device functions, streams, and
    `cuda.atomic.add` work. A Philox4x32-10 generator written as device
    functions compiles and gives correct moments for 10^6 unit steps.
    Proposal for Phase 2: Philox, keyed by the seed and the walker index,
    counter from the time step. It needs no state array, and results do not
    depend on the block size.
- [x] Run the test suite of `main` with the current backend. Record the
  failures.
  - Evidence: NumPy 2.5 removed `np.trapz`, so 6 gradient tests and 2
    simulation tests fail. In `disimpy-baseline`: 32 passed, 12 failed. All
    substrate simulation tests pass. The 12 device-function unit tests fail
    because they give host arrays to a kernel on a stream, and numba-cuda
    0.30 rejects this ("NumPy only supports stream=None").
- [x] Record reference signals and tolerances for free, sphere, cylinder,
  ellipsoid, periodic mesh, non-periodic mesh, and permeable mesh substrates.
  Use analytical solutions where they exist.
  - Evidence: `benchmarks/results/main.json` (commit f1d9742, 10^4 walkers,
    1000 time steps, 100 b-values to 3 ms/µm²). Maximum absolute error
    against the reference: free 0.004; sphere and cylinder against MISST
    0.001 to 0.009; isotropic ellipsoid against the sphere 0.001; periodic
    and non-periodic cylinder mesh against MISST 0.002; fully permeable mesh
    against free 0.003.
  - Tolerance for Phase 2: |z| < 5 for each signal, from the standard errors
    of both runs (`run.py --compare`).
- [x] Add `benchmarks/` with fixed scenarios, including one large mesh. Record
  the run times and the GPU memory use. Set a target for mesh size.
  - Evidence: `python benchmarks/run.py OUTPUT.json` takes approximately
    2.5 minutes. Analytical substrates: 0.10 to 0.14 s. Every mesh takes
    approximately 11 s (588 to 81 920 triangles), and 10 s of this is the
    `time.sleep(1e-2)` in each time step. Neuron mesh (29 688 triangles):
    21 s. Peak memory: 150 MiB (analytical) and 540 MiB (meshes).
  - Evidence: with `init_pos="intra"`, a non-periodic mesh, and the default
    `n_sv`, `_fill_mesh` did not finish in 9 minutes. A Python loop removes
    the voxel-boundary triangles from the subvoxel lists. The benchmark uses
    `n_sv=(10, 10, 25)` for this scenario.
  - Target: 10^7 triangles and 10^6 walkers on a 12 GB GPU. Measure this
    target separately in Phase 4, outside the quick benchmark.

Gate: the references and the benchmark results are recorded.

### 1. Packaging, CI, and repository

- [x] Add `pyproject.toml`. Define the version in one location and read it
  with `importlib.metadata`. Remove `setup.py`.
  - Evidence: hatchling backend. Runtime dependencies: numba and numpy.
    Matplotlib is the `plot` extra. The wheel installs and imports in a clean
    Python 3.15 environment without matplotlib.
- [x] Put the test, docs, and lint dependencies in dependency groups.
  - Evidence: `test`, `docs`, `lint`, and `dev` (all three) groups.
- [x] Replace `np.trapz` (removed in NumPy 2).
  - Evidence: `np.trapezoid`. The CPU tests pass with NumPy 2.5.5 and
    `-W error::DeprecationWarning`.
- [x] Move the tests to `tests/`. Remove `disimpy.tests` from the wheel.
  Convert the test meshes from `.pkl` to `.npz`. Put the tutorial meshes in
  package data.
  - Evidence: the wheel is 0.9 MB and contains only the package and
    `disimpy/data/` (the example mesh and the neuron STL for the meshio
    example). The full suite gives the
    same result as `main` (32 passed, 12 failed). `mesh_neuron` and
    `mesh_periodic` give the same signals as `main.json` (max |z| = 0).
- [x] Use Ruff to lint and format.
  - Evidence: rules `E4`, `E7`, `E9`, `F`, `I`, and `UP`. `ruff check .` and
    `ruff format --check .` pass. The changes are mechanical. The test results
    do not change.
- [x] CI: lint, CPU tests on Linux for Python 3.11 to 3.15, CPU tests on
  Windows, docs build, and wheel build and installation.
  - Evidence: all 10 jobs pass on #46, including the Windows tests and the
    wheel installation on Windows.
- [x] Use Dependabot for GitHub Actions only.
  - Evidence: monthly grouped updates with a 7-day cooldown. Dependabot reads
    the configuration from `main`, so it starts after the release merge.
- [x] Repository settings: read-only workflow token, required CI and Read the
  Docs checks on `main`, secret scanning with push protection, the `testpypi`
  and `pypi` environments for `v*` tags, and Read the Docs builds of pull
  requests.
  - Evidence: the `main` protection requires `check` (GitHub Actions) and
    `docs/readthedocs.org:disimpy` (Read the Docs app). Only `v*` tags can
    deploy to the environments. The Read the Docs GitHub App builds each pull
    request: #81 was the first Read the Docs build of the v0.4.0
    documentation, with no warnings.
- [x] Add the release workflow. The owner must add the trusted publishers on
  PyPI and TestPyPI.
  - Evidence: `.github/workflows/release.yml` runs on `v*` tags. Pre-release
    tags publish only to TestPyPI. A version that is not `X.Y.Z` (for example
    `0.4.0.dev0` or `0.4.0rc1`) is a pre-release. `actionlint` and `zizmor`
    pass. The owner added the trusted publishers on PyPI and TestPyPI for
    `release.yml` and the `pypi` and `testpypi` environments.
  - Evidence: the workflow now runs when a GitHub release is published, as in
    dexsnake. The notes are written by hand. The pre-release flag must agree
    with the version. A full release must be on `main` and pass CI there.
    `actionlint` and `zizmor` pass.
- [x] Rename `license.txt` to `LICENSE`. Check the name of the Read the Docs
  configuration file. Add `CITATION.cff` for the JOSS paper.
  - Evidence: `.readthedocs.yaml` is the documented name. `cffconvert
    --validate` passes. The wheel contains `LICENSE` and
    `License-Expression: MIT`.

Gate: CI passes. The wheel installs and imports on Linux and Windows.

### 2. Backend migration and one simulation flow

Do this before the fixes in Phase 3, so that the Phase 0 references stay valid
for the comparison.

- [x] Port the kernels to Numba-CUDA-MLIR.
  - Evidence: `cu12` and `cu13` extras. Numba-CUDA-MLIR needs the CUDA runtime
    library at import, so CI and Read the Docs install `cu13`. All 25 GPU
    tests pass (`main`: 12 fail). `run.py --compare` against `main.json`: max
    |z| = 1.23 over all scenarios. Run times and memory do not change.
- [x] Select the random number generator from the Phase 0 findings.
  - Evidence: Philox4x32-10 keyed by the seed. The counter is the walker index,
    the time point, and the draw index, so there is no state array, and the
    results do not depend on the block size. It agrees with the Random123
    known-answer vectors. One draw gives a uniform unit step from two uniform
    numbers.
- [x] Use one flow for all substrates: prepare, run, and reduce. Use one phase
  update.
  - Evidence: one time loop and one `_cuda_update_phases`. The kernels take
    the gradient array without a split into x, y, and z. Signals are
    bit-identical in all scenarios. Run times do not change (1.0 to 1.2).
- [x] Remove `time.sleep` from the mesh time loop and the host
  synchronisations that are not necessary.
  - Evidence: the loop synchronises only for a trajectory or the progress
    output. Signals are bit-identical. Speed-up on the same GPU: 8 to 22 for
    the meshes (neuron 2.2), 1.4 to 1.5 for the analytical substrates. The GPU
    tests take 95 s (was 280 s).

Gate: all substrates agree with the Phase 0 references in statistical
tolerance.

### 3. Correctness and consistency

Each fix has a test that fails before the fix.

- [x] Time grid: `gradients.py` integrates q and b over `n_t - 1` intervals.
  `simulation` does `n_t` steps and uses the position after each step for the
  phase. Define one time grid and use it everywhere.
  - Evidence: the walkers are at the `n_t` time points and take `n_t - 1`
    steps. The phase is the trapezoidal sum, as in `calc_q` and `calc_b`. New
    test: the exact signal of this scheme on a 5-point grid (old code: 0.513,
    exact: -0.730). `run.py --compare` against `main.json`: max |z| = 1.28.
- [x] `perm_prob` also applies to the voxel boundaries of non-periodic meshes,
  so walkers can leave the voxel. Apply it only to the mesh triangles.
  - Evidence: the kernel reflects on the 12 boundary triangles. New test: with
    `perm_prob=1.0`, all walkers stay in the voxel (fails before the fix). The
    benchmark signals do not change (the permeable scenarios are periodic).
- [x] Confine walkers that start on voxel faces, edges, or corners.
  - Evidence: before, 48 to 89 % of the walkers that start on the faces,
    edges, or corners of a non-periodic voxel left it. The collision check does
    not detect a boundary at distance 0. Now positions on the boundary move
    `epsilon` into the voxel, and positions outside the voxel raise
    `ValueError`. New test. The benchmark signals do not change.
- [x] Inside test for `init_pos="intra"` and `"extra"`: ray parity is not
  reliable on edges and vertices, and the number of intersections has a hard
  limit of 1000. Examine #38.
  - Evidence: the kernel counts each intersection only in the subvoxel that
    contains it, so it needs no list of triangles and no limit. It skips the
    voxel-boundary triangles, so the Python loop that removed them is gone.
    New test with 600 slabs: before, no point was in the first sixth of the
    slabs (expected 1/6). A non-periodic `intra` fill with the default `n_sv`
    takes 0.9 s (Phase 0: more than 9 minutes). Mesh GPU memory: 160 to
    170 MiB (was 520 to 540 MiB). Benchmark signals do not change. Edge and
    vertex hits have probability 0 for random points. #38 has no
    reproducible example.
- [x] Change the default `seed` to `None` (#25).
  - Evidence: `seed=None` draws a seed from 0 to 2**32 - 1 (the range of
    `np.random.seed`). Values outside this range raise `ValueError`.
    `add_noise_to_data` uses a `Generator`: before, `seed=0` was not
    reproducible, and the function changed the global NumPy state. The tests
    give the seed explicitly. New tests fail before the change.
- [x] Remove the package-wide warning filters (#28).
  - Evidence: `import disimpy` does not change `warnings.filters`. The only
    warning of a simulation was the low-occupancy warning of Numba-CUDA-MLIR,
    which it gives for fewer than 128 blocks (16 384 walkers). `simulation`
    and `_fill_mesh` ignore it only around their own launches. The iteration
    warning has `RuntimeWarning` and `stacklevel=2`. New tests fail before the
    change.
- [x] Validation: accept all real numbers and real arrays. Use the error
  conventions.
  - Evidence: `utils._real`, `_integer`, `_bool`, `_array`, and `_rotation`
    check the type (`TypeError`) and the value (`ValueError`) and return
    `float`, `int`, `bool`, or contiguous `float64` or `int64` arrays. NumPy
    scalars, integer arrays, and lists are accepted. `faces` must index
    `vertices`. The messages follow the conventions and contain no arrays.
    `pgse` is in the `pgse` item.
- [x] Rotations: in the cylinder code, `R` rotates from the lab frame to the
  cylinder frame. In the ellipsoid code, `R` rotates from the ellipsoid frame
  to the lab frame. Use one convention.
  - Evidence: the cylinder substrate stores `R`, which rotates the x-axis of
    the cylinder frame to `orientation`. Both kernels take `R` and `R.T` (lab
    to substrate frame) and use them the same way. New test. The benchmark
    signals do not change (max |z| = 0).
- [x] `pgse`: the docstring calls `delta` the diffusion encoding time and
  `DELTA` the diffusion time. They are the pulse duration and the pulse
  separation. Make the waveform directly, without the interpolation of 10^6
  time points.
  - Evidence: each sample is the fraction of its trapezoidal interval that a
    pulse covers, so each pulse has the area `delta`. Against
    b = gamma^2 G^2 delta^2 (DELTA - delta/3): error 4e-6 with 1000 time
    points (before: 8e-3) and 9e-4 with 57 (before: 0.12). Before, a zero
    b-vector for b = 0 gave NaN (now zero). New tests fail before the change.
- [x] Consistency sweep. Known items on `main`:
  - Terms: walker, random walker, spin, and point; triangle and face;
    semiaxes and semi-axes; time point and time step.
  - Spelling: centre and center, colour and color, normalize, visualize.
  - Names: `n_walkers`, `n_points`, `n`, and `gradient.shape[1]` for sizes;
    `bvals` and `b`.
  - Shapes: `positions` has walkers first and `phases` has walkers last; the
    gradient is split into `g_x`, `g_y`, and `g_z` on the GPU; the docstring
    shape of `xs` is wrong.
  - Docstrings: underline lengths of 5 to 11; parameters that do not agree
    with the code (`_fill_mesh`, `_cuda_reflection`, `periodic`); three type
    spellings for arrays; boilerplate `Returns None`.
  - Errors: `%` and f-strings; messages with and without a full stop; array
    contents in messages; bare `Exception` and `except:`; warnings without
    a category.
  - Code: a `return` at the end of most functions; `_aabb_to_mesh` in two
    modules; CPU and GPU copies of the dot and cross products; five copies of
    the simulation loop and the phase update; unused imports; `int32` and
    `int` indices.
  - Typos: arrray, whos whose, fnd, wihtout, Moller.
  - Evidence (code): removed the second `_aabb_to_mesh` and 64 bare `return`
    statements; `int64` indices; `_cuda_normalise_vector`. The test data
    names use underscores since #44. The CPU dot and cross products stay
    until the mesh subdivision rewrite in Phase 4.
  - Evidence (docs): private functions have one-line summaries. Public
    functions have numpydoc sections with the types, shapes, and units, and
    no `Returns None`. All underlines have the length of their heading.
    Terms and spelling follow `AGENTS.md`. `phases` has the shape
    `(n_measurements, n_walkers)`, as the signals of all walkers. The
    notebook texts change in Phase 5, when the notebooks run again.
  - Files: hyphens and underscores in test data names.

Gate: all tests pass on the GPU, and CI passes.

### 4. Performance and scaling

Each change has measurements before and after, and a numerical regression
check.

- [x] Do many time steps in each kernel launch. Keep the launches below the
  display watchdog limit. Keep the positions and the random states in
  registers.
  - Evidence: one kernel factory runs the step function of each substrate
    for many time points. The positions stay in registers, and the Philox
    generator has no state. The kernel keeps the positions of 16 time points
    and then adds their phases, so it reads and writes each phase once for
    16 time points. It skips the time points at which all gradients are
    zero. The host sizes each launch to about 0.1 s. The benchmark signals
    are bit-identical. On the RTX 5070 Laptop GPU with 1000 time points and
    100 measurements, the simulation time per walker step goes from 7.05 ns
    to 3.80 ns (free, 10^6 walkers), from 8.00 ns to 4.94 ns (cylinder,
    10^6 walkers), and from 15.9 ns to 11.8 ns (neuron mesh, 10^5 walkers).
- [x] Examine the memory layout of the gradients and the phases.
  - Evidence: the layout is correct. Adjacent threads read adjacent phases
    (`(n_measurements, n_walkers)`), and all threads read the same gradient
    value. The phase update is limited by FP64 arithmetic (about 230
    GFLOP/s), not by memory. The host now scales the gradient with the
    trapezoidal weights and gamma * dt, so the kernel does three multiply-adds
    for each update. Free diffusion, 10^6 walkers, 1000 time points, 100
    measurements: 2.16 ns before, 1.85 ns after per walker step (gradient on
    at all time points: 4.25 ns before, 3.62 ns after). The benchmark signals
    change by at most 2.2e-16, max |z| = 0.00.
- [x] Mesh subdivision: replace the Python loops (#35). If possible, remove
  the Numba dependency.
  - Evidence: array operations on batches of 2^16 triangles find the
    candidate subvoxels with `searchsorted` and do the Akenine-Möller test on
    all triangle-subvoxel pairs. The output is bit-identical to the old code
    on 17 cases (test meshes, a rotated neuron mesh, non-periodic meshes,
    three `n_sv`, and lattices). 655 360 triangles: 6.50 s before, 2.01 s
    after. The first mesh does not wait for the Numba compilation (benchmark
    `mesh_periodic` preparation: 2.68 s before, 0.09 s after). The benchmark
    signals are bit-identical. Numba is not a dependency any more.
- [x] Choose the subvoxels from the mesh and sample the mesh positions from
  candidate subvoxels.
  - Evidence: the default subvoxel side is the square root of the mean
    triangle area (at most about 2^23 subvoxels). The kernels find a subvoxel
    with `floor`. One ray in each column classifies the subvoxels without
    triangles, and each walker samples from the other subvoxels. Neuron mesh:
    10^5 'intra' positions 37.7 s before, 0.08 s after; walk 10.51 ns before,
    4.46 ns after per walker step. The positions agree with the old sampler
    (chi-squared over 8 seeds). Benchmark max |z| 1.05.
- [ ] Deferred to a later release: Mesh traversal: compare a uniform grid
  with 3D-DDA traversal and a bounding volume hierarchy. Examine the memory
  per triangle and the scaling to large meshes.
- [ ] Deferred to a later release: Precompute the triangle data that the
  collision test uses.
- [x] Sample the initial positions on the GPU.
  - Evidence: one Philox kernel samples the positions in the sphere, the
    cylinder, and the ellipsoid by rejection (stream 2 of the counter). The
    mesh already samples 'intra' and 'extra' on the GPU, and 'uniform' uses
    `numpy.random.default_rng(seed)`. The global NumPy seed and Numba are not
    in `simulations.py` any more. 10^6 positions: 0.13 to 0.19 s before,
    0.003 to 0.006 s after. 10^7 positions: 1.2 to 1.8 s before, 0.04 to
    0.05 s after. Benchmark against the result before: max |z| = 1.76. The
    new tests check the uniform distribution and the independence of the
    block size.
- [x] Write the trajectories in chunks to the `.npy` file.
  - Evidence: the kernel writes the positions to a GPU buffer of at most
    256 MiB, and the host copies the buffer to a `.npy` file that
    `open_memmap` opens. Launches with a trajectory file now also do many
    time steps. The trajectories are bit-identical to the old text files,
    and the signals do not change. Sphere, 1000 walkers and 1000 time points:
    1.67 s before, 0.03 s after. 10^5 walkers and 100 time points: 15.4 s
    before, 0.17 s after. The files are 2.9 times smaller. `show_traj` and
    the tutorial use the `.npy` file. New test.
- [x] Remove the host transfers that are not necessary.
  - Evidence: the kernel calculates the phases at time point 0, so the host
    does not calculate or upload the initial phases. A GPU kernel calculates
    the signals and their partial sums in a fixed order, so the host copies
    only the partial sums, or the signals if `all_signals` is True. The
    benchmark signals change by at most 3.3e-16 (summation order). The time
    per walker step goes from 3.80 ns to 2.20 ns (free, 10^6 walkers), from
    4.94 ns to 3.48 ns (cylinder, 10^6 walkers), and from 11.8 ns to 9.47 ns
    (neuron mesh, 10^5 walkers). New test of the walkers that exceed
    `max_iter`.

Gate: the benchmarks show the gains, and all GPU tests pass.

### 5. Documentation

- [x] Installation: Linux, Windows, drivers, and the `cu12` and `cu13` extras.
  - Evidence: `installation.rst` (from #50).
- [x] Run the tutorial and the validation notebooks on the GPU. Store the
  outputs, because Read the Docs has no GPU.
  - Evidence: both notebooks run without errors or warnings on the RTX 5070
    Laptop GPU. `nbsphinx_execute = "never"`. The validation signals agree
    with MISST and the analytical results. The b-value axis label is in
    s/m^2 (before: ms/um^2 for values in s/m^2).
- [x] Make the API reference agree with the code.
  - Evidence: `sphinx -W` builds the reference without warnings.
- [x] Write the release notes.
  - Evidence: `docs/source/release_notes.rst`.

### 6. Release

- [ ] Publish the pre-release `v0.4.0rc1` from `release/v0.4.0` to
  TestPyPI. Install it in a clean environment on Linux and, if possible, on
  Windows.
- [ ] Merge `release/v0.4.0` into `main`. Publish the release `v0.4.0` from
  `main` to PyPI.
- [ ] Delete `PLAN.md`. Delete the stale branches. Close pull request #40.

## Parts to review in other branches

- `dev`: `pyproject.toml`, CI, `np.trapezoid`, plotting imports only when
  necessary.
- Pull request #40: `perm_prob` only on membrane triangles, many time steps
  in each launch, trajectory batches, initial positions on the GPU, no upload
  of unused mesh data, the mesh sampling grid, and the release workflow.

## Out of scope

FP32, a CPU simulation backend, AMD and Apple GPUs, more than one GPU,
conda-forge, new substrates, and new mesh file formats.
