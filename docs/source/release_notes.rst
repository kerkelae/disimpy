*************
Release notes
*************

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
- Disimpy needs Python 3.11 or newer and NumPy 2. Numba is not a dependency
  any more. Matplotlib is in the optional :code:`plot` extra.
- Disimpy supports Linux and Windows.

Changes to the API
******************

- ``simulation``: the default of ``seed`` is None, which gives a random seed.
  Before, the default was 123.
- ``simulation``: ``traj`` is the path of a ``.npy`` file with an array of
  shape (n_t, n_walkers, 3). Before, it was a text file.
  ``utils.show_traj`` reads the ``.npy`` file.
- ``simulation``: ``max_iter`` is the maximum number of collisions of a walker
  in one time step. Before, ``max_iter=1`` flagged all walkers.
- ``substrates.mesh``: the default of ``n_sv`` is None, which sets the side
  of a subvoxel to the square root of the mean area of the triangles. Before,
  the default was 50 subvoxels along each axis.
- Mesh sampling with ``init_pos='intra'`` or ``'extra'`` raises
  ``ValueError`` if the surface has an open edge that is not on a voxel face
  normal to the y-axis or the z-axis, or if the sampled space is empty.
  Before, the sampling could put walkers on the wrong side of the surface or
  not stop.
- Wrong inputs raise ``TypeError`` or ``ValueError`` with a clear message.
- Importing Disimpy does not change the warning filters.

Corrections
***********

- The walkers are at the time points of the gradient array. The phase is the
  trapezoidal sum over the time points. Before, the phase used the gradient
  at time point t with the position at time point t + 1, and the simulation
  did one step too many. A trajectory has n_t time points (before: n_t + 1).
  The gradient array must have at least 2 time points.
- ``gradients.pgse`` makes the waveform directly, so each pulse has the
  correct area. The b-value error is 2e-6 with 1000 time points (before:
  8e-3).
- ``gradients.calc_b`` calculates the b-value of the phases that the
  simulation calculates. Thus, the signal of free diffusion is
  exp(-b * D) to the second order in b also on a coarse time grid. Before,
  the b-value of a balanced gradient with 3 time points was half of the
  correct value, and with 2 time points it was 0. With 1000 time points,
  the difference is 3e-6.
- Non-periodic meshes: the voxel boundaries are impermeable, also if
  ``perm_prob`` is more than 0, and walkers that start on the boundaries stay
  in the voxel. A permeable membrane on a voxel boundary reflects the
  walkers.
- Mesh sampling with ``init_pos='intra'`` or ``'extra'`` counts each
  intersection once and has no limit on the number of intersections.

Performance
***********

On an NVIDIA RTX 5070 Laptop GPU, with 1000 time points and 100
measurements, the time for each walker step is (in brackets: before the
performance changes of this release):

- Free diffusion, 10^6 walkers: 1.85 ns (7.05 ns).
- Cylinder, 10^6 walkers: 3.22 ns (8.00 ns).
- Neuron mesh, 10^5 walkers: 4.46 ns (15.9 ns).

The kernels do many time steps in each launch, and the GPU samples the initial
positions and calculates the signals. Writing trajectories is 55 to 90 times
faster. The mesh preparation is 2 to 4 times faster and does not need a
compilation step. The sampling of 10^5 positions inside the neuron mesh takes
0.08 s (38 s).
