# Plan for v0.4.0

Status: Phase 0. Base branch: `release/v0.4.0`. Updated: 12 December 2026.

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
- Python: `>=3.11` without an upper limit. CI tests 3.11 to 3.15.
- Precision: FP64 for all computations.
- Runtime dependencies: NumPy and Numba-CUDA-MLIR. Numba stays only while the
  mesh preparation needs it. Matplotlib becomes the optional `plot` extra.
- Tests: CI runs the CPU tests. The GPU tests run locally on a physical GPU.
- Trajectories: one `.npy` file with shape `(n_t + 1, n_walkers, 3)`, written
  in chunks with `numpy.lib.format.open_memmap`. This replaces the text file.
- Seeded results can change if they are correct.
- Releases: tag `vX.Y.Z` on `main`. GitHub Actions builds the sdist and the
  wheel and publishes them with PyPI trusted publishing. The GitHub release
  contains concise release notes.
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

- [ ] Make a Numba-CUDA-MLIR environment for the RTX 5070 Laptop GPU (compute
  capability 12.0). Record the GPU, driver, CUDA, Python, and package
  versions.
- [ ] Find out if Numba-CUDA-MLIR has a CPU simulator and if its `random`
  module is deprecated. Make sure that local arrays, device functions,
  streams, and atomics work as in Numba-CUDA.
- [ ] Run the test suite of `main` with the current backend. Record the
  failures.
- [ ] Record reference signals and tolerances for free, sphere, cylinder,
  ellipsoid, periodic mesh, non-periodic mesh, and permeable mesh substrates.
  Use analytical solutions where they exist.
- [ ] Add `benchmarks/` with fixed scenarios, including one large mesh. Record
  the run times and the GPU memory use. Set a target for mesh size.

Gate: the references and the benchmark results are recorded.

### 1. Packaging, CI, and repository

- [ ] Add `pyproject.toml`. Define the version in one location and read it
  with `importlib.metadata`. Remove `setup.py`.
- [ ] Put the test, docs, and lint dependencies in dependency groups.
- [ ] Replace `np.trapz` (removed in NumPy 2).
- [ ] Move the tests to `tests/`. Remove `disimpy.tests` from the wheel.
  Convert the test meshes from `.pkl` to `.npz`. Put the tutorial meshes in
  package data.
- [ ] Use Ruff to lint and format.
- [ ] CI: lint, CPU tests on Linux for Python 3.11 to 3.15, CPU tests on
  Windows, docs build, and wheel build and installation.
- [ ] Use Dependabot for GitHub Actions only.
- [ ] Repository settings: read-only workflow token (done), a required CI check
  on `main`, and secret scanning.
- [ ] Add the release workflow. The owner must add the trusted publishers on
  PyPI and TestPyPI.
- [ ] Rename `license.txt` to `LICENSE`. Check the name of the Read the Docs
  configuration file. Add `CITATION.cff` for the JOSS paper.

Gate: CI passes. The wheel installs and imports on Linux and Windows.

### 2. Backend migration and one simulation flow

Do this before the fixes in Phase 3, so that the Phase 0 references stay valid
for the comparison.

- [ ] Port the kernels to Numba-CUDA-MLIR.
- [ ] Select the random number generator from the Phase 0 findings.
- [ ] Use one flow for all substrates: prepare, run, and reduce. Use one phase
  update.
- [ ] Remove `time.sleep` from the mesh time loop and the host
  synchronisations that are not necessary.

Gate: all substrates agree with the Phase 0 references in statistical
tolerance.

### 3. Correctness and consistency

Each fix has a test that fails before the fix.

- [ ] Time grid: `gradients.py` integrates q and b over `n_t - 1` intervals.
  `simulation` does `n_t` steps and uses the position after each step for the
  phase. Define one time grid and use it everywhere.
- [ ] `perm_prob` also applies to the voxel boundaries of non-periodic meshes,
  so walkers can leave the voxel. Apply it only to the mesh triangles.
- [ ] Confine walkers that start on voxel faces, edges, or corners.
- [ ] Inside test for `init_pos="intra"` and `"extra"`: ray parity is not
  reliable on edges and vertices, and the number of intersections has a hard
  limit of 1000. Examine #38.
- [ ] Change the default `seed` to `None` (#25).
- [ ] Remove the package-wide warning filters (#28).
- [ ] Validation: accept all real numbers and real arrays. Use the error
  conventions.
- [ ] Rotations: in the cylinder code, `R` rotates from the lab frame to the
  cylinder frame. In the ellipsoid code, `R` rotates from the ellipsoid frame
  to the lab frame. Use one convention.
- [ ] `pgse`: the docstring calls `delta` the diffusion encoding time and
  `DELTA` the diffusion time. They are the pulse duration and the pulse
  separation. Make the waveform directly, without the interpolation of 10^6
  time points.
- [ ] Consistency sweep. Known items on `main`:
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
  - Files: hyphens and underscores in test data names.

Gate: all tests pass on the GPU, and CI passes.

### 4. Performance and scaling

Each change has measurements before and after, and a numerical regression
check.

- [ ] Do many time steps in each kernel launch. Keep the launches below the
  display watchdog limit. Keep the positions and the random states in
  registers.
- [ ] Examine the memory layout of the gradients and the phases.
- [ ] Mesh subdivision: replace the Python loops (#35). If possible, remove
  the Numba dependency.
- [ ] Mesh traversal: compare a uniform grid with 3D-DDA traversal and a
  bounding volume hierarchy. Examine the memory per triangle and the scaling
  to large meshes.
- [ ] Precompute the triangle data that the collision test uses.
- [ ] Sample the initial positions on the GPU.
- [ ] Write the trajectories in chunks to the `.npy` file.
- [ ] Remove the host transfers that are not necessary.

Gate: the benchmarks show the gains, and all GPU tests pass.

### 5. Documentation

- [ ] Installation: Linux, Windows, drivers, and the `cu12` and `cu13` extras.
- [ ] Run the tutorial and the validation notebooks on the GPU. Store the
  outputs, because Read the Docs has no GPU.
- [ ] Make the API reference agree with the code.
- [ ] Write the release notes.

### 6. Release

- [ ] Publish `0.4.0rc1` to TestPyPI. Install it in a clean environment on
  Linux and, if possible, on Windows.
- [ ] Merge `release/v0.4.0` into `main`. Tag `v0.4.0`. Publish to PyPI.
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
