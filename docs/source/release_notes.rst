*************
Release notes
*************

0.5.0
#####

Mesh preparation
****************

- ``substrates.mesh`` now needs an NVIDIA GPU. It divides the mesh into
  subvoxels on the GPU and keeps the prepared arrays on the host for reuse.
- Triangle indices within a subvoxel can appear in any order. For collisions
  at the same distance, walkers use the lowest triangle index in the first
  subvoxel with a hit at that distance.
- The default grid takes the number of triangles and free GPU memory into
  account. Large meshes can use finer grids. If the grid changes, a given
  seed can produce different initial positions for ``'intra'`` and
  ``'extra'``. Set ``n_sv`` to reuse a specific grid.
- The first simulation that samples inside or outside the mesh checks the
  surface. Later simulations on the same substrate reuse that check.
  Build a new substrate if the geometry changes. See :doc:`reference`.

Simulation
**********

- Sampling and walking share one copy of the mesh on the GPU. Sampling
  stops a ray when it reaches a subvoxel with a known classification.
- The simulation calculates only the requested signals and reuses the
  phase array when possible. It copies trajectories directly into the
  output file in chunks.

Performance
***********

On an NVIDIA RTX 5070 Laptop GPU, preparation of the neuron mesh took
20.9 ms (377 ms in 0.4.0). Preparation of the lattice with 81,920 triangles
took 18.1 ms (1,182 ms in 0.4.0). These are the medians of three runs after
kernel compilation. The first mesh also incurs the cost of compilation.
The grids, triangles in each subvoxel and subvoxel offsets matched exactly.
The mean signals matched 0.4.0 in all 13 benchmark scenarios.

0.4.0
#####

This release changes the GPU backend, makes the simulations faster, and fixes
errors in the simulation method. Seeded results are different from the
results of earlier versions.

Installation
************

- Disimpy uses Numba-CUDA-MLIR. The CUDA toolkit comes from pip packages, so
  you need only an NVIDIA driver. Install with the extra that agrees with the
  CUDA version of your driver: :code:`pip install "disimpy[cu13]"` or
  :code:`pip install "disimpy[cu12]"`.
- :code:`import disimpy` needs the :code:`cu12` or :code:`cu13` extra. Before,
  the import worked without CUDA.
- Disimpy needs a GPU with compute capability 7.0 or higher (7.5 or higher
  with :code:`cu13`). Version 0.3 also supported older GPUs.
  See :doc:`installation`.
- Numba-CUDA-MLIR must be version 0.6.1 or newer and older than 0.7.
- Disimpy needs Python 3.11 or newer and NumPy 2. Numba, SciPy, and pytest are
  not dependencies any more. Matplotlib is in the optional :code:`plot` extra.
- Disimpy is tested on Linux.

Changes to the API
******************

- ``simulation``: the default of ``seed`` is None, which gives a random seed.
  Before, the default was 123.
- ``simulation``: ``traj`` is the path of a ``.npy`` file with an array of
  shape (n_t, n_walkers, 3). Before, it was a text file.
  ``utils.show_traj`` reads the ``.npy`` file.
- ``simulation``: ``max_iter`` is the maximum number of collisions of a walker
  in one time step. Before, ``max_iter=1`` flagged all walkers.
- ``simulation``: the warning for walkers that exceed ``max_iter`` is a
  ``RuntimeWarning`` with the number of walkers. Before, it was a
  ``UserWarning`` with the indices of the walkers.
- ``simulation``: ``seed`` must be from 0 to 2**32 - 1, ``cuda_bs`` must be
  from 1 to 1024, and ``epsilon`` must be positive. For a non-periodic mesh,
  the initial positions must be in the voxel.
- ``substrates.mesh``: the default of ``n_sv`` is None, which sets the side
  of a subvoxel to the square root of the mean area of the triangles. Before,
  the default was 50 subvoxels along each axis.
- ``substrates.mesh``: ``permeability`` replaces ``perm_prob``. It is the
  membrane permeability in m/s. The simulation calculates the crossing
  probability from the permeability, the diffusivity, and the time step.
  Thus, the permeability does not depend on ``dt`` if the crossing
  probability is much smaller than 1. The simulation gives a warning if the
  probability is more than 0.05. Before, ``perm_prob`` was the crossing
  probability, and the permeability increased in proportion to
  1 / sqrt(``dt``).
- ``substrates.mesh``: the substrate object does not have the attributes
  ``perm_prob``, ``xs``, ``ys``, ``zs``, and ``subvoxel_indices``.
- ``gradients.pgse``: the gradient at the first and the last time point is not
  zero. Before, it was zero.
- ``utils.vec2vec_rotmat`` raises ``ValueError`` for a zero vector. Before, it
  returned NaN.
- ``utils.show_mesh`` uses ``numpy.random.default_rng``. Thus, the colours of
  the triangles are different.
- Mesh sampling with ``init_pos='intra'`` or ``'extra'`` raises
  ``ValueError`` if the surface has an open edge that is not on a voxel face
  normal to the y-axis or the z-axis, or if the sampled space is empty.
  Before, the sampling could put walkers on the wrong side of the surface or
  not stop.
- The wheel does not contain the tests. ``disimpy.tests`` and
  ``disimpy.tests.test_all()`` are removed. To check an installation, see
  :doc:`installation`.
- The meshes for the tutorial are ``disimpy/data/example_mesh.npz`` and
  ``disimpy/data/neuron_mesh.stl``. Before, they were
  ``disimpy/tests/example_mesh.pkl`` and ``disimpy/tests/neuron-model.stl``.
- ``add_noise_to_data`` uses ``numpy.random.default_rng``. Thus, the noise for
  a given seed is different, and the function does not change the global
  NumPy random state. ``simulation`` does not set the global NumPy seed.
- ``add_noise_to_data`` raises ``TypeError`` for complex data. Before, it
  accepted complex data.
- Wrong inputs raise ``TypeError`` or ``ValueError`` with a clear message.
  Before, a wrong type raised ``ValueError``, and some errors were of the type
  ``Exception``.
- Importing Disimpy does not change the warning filters.

Corrections
***********

- The walkers are at the time points of the gradient array. The phase is the
  trapezoidal sum over the time points. Before, the phase used the gradient
  at time point t with the position at time point t + 1, and the simulation
  did one step too many. A trajectory has n_t time points (before: n_t + 1).
  The gradient array must have at least 2 time points.
- ``gradients.pgse`` makes the waveform directly, so each pulse has the
  correct area. For delta = 15 ms, DELTA = 50 ms, and 1000 time points, the
  relative error of the b-value is 2e-6 (before: 5e-3).
- ``gradients.calc_b`` calculates the b-value of the phases that the
  simulation calculates. Thus, the signal of free diffusion is
  exp(-b * D) to the second order in b also on a coarse time grid. Before,
  the b-value of a balanced gradient with 3 time points was half of the
  correct value, and with 2 time points it was 0. For the same PGSE gradient
  with 1000 time points, the difference is 3e-6.
- Non-periodic meshes: the voxel boundaries are impermeable, also if
  ``permeability`` is more than 0, and walkers that start on the boundaries
  stay in the voxel. A permeable membrane on a voxel boundary reflects the
  walkers.
- Mesh sampling with ``init_pos='intra'`` or ``'extra'`` counts each
  intersection once and has no limit on the number of intersections.
- ``utils.vec2vec_rotmat`` returns a rotation for opposite vectors. Before,
  it returned a reflection.
- ``gradients.load_camino_scheme_file`` reads a file with one measurement.

Performance
***********

On an NVIDIA RTX 5070 Laptop GPU, in the benchmark scenarios with 1000 time
points and 100 measurements, the median time for each walker step in three
runs is (in brackets: version 0.3):

- Free diffusion, 10^6 walkers: 3.33 ns (8.69 ns), 2.6 times faster.
- Cylinder, 10^6 walkers: 4.46 ns (8.87 ns), 2.0 times faster.
- Neuron mesh, 10^5 walkers inside the mesh, including the sampling of the
  initial positions: 91.9 ns (716 ns), 7.8 times faster.

On a laptop GPU, the times can vary by 15% between runs.

To measure these values, use
:code:`python benchmarks/run.py OUTPUT.json --scenarios free cylinder_long_pulse --n-walkers 1000000`
and :code:`python benchmarks/run.py OUTPUT.json --scenarios mesh_neuron --n-walkers 100000`.

The kernels do many time steps in each launch, and the GPU samples the initial
positions and calculates the signals. Writing trajectories is 55 to 90 times
faster. The mesh preparation does not need a compilation step. The sampling
of 10^5 positions inside the neuron mesh takes 0.08 s (38 s).
