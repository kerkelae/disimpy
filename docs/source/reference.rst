*********
Reference
*********

disimpy.gradients
#################

.. automodule:: disimpy.gradients
.. autofunction:: disimpy.gradients.calc_b
.. autofunction:: disimpy.gradients.calc_q
.. autofunction:: disimpy.gradients.interpolate_gradient
.. autofunction:: disimpy.gradients.load_camino_scheme_file
.. autofunction:: disimpy.gradients.pgse
.. autofunction:: disimpy.gradients.rotate_gradient
.. autofunction:: disimpy.gradients.set_b

disimpy.simulations
###################

.. automodule:: disimpy.simulations
.. autofunction:: disimpy.simulations.add_noise_to_data
.. autofunction:: disimpy.simulations.simulation

disimpy.substrates
##################

.. automodule:: disimpy.substrates
.. autofunction:: disimpy.substrates.cylinder
.. autofunction:: disimpy.substrates.ellipsoid
.. autofunction:: disimpy.substrates.free
.. autofunction:: disimpy.substrates.mesh
.. autofunction:: disimpy.substrates.sphere

Reusing a large mesh
====================

Build the substrate once and pass it to each simulation. The substrate
stores the subdivision and, after the first successful surface check for
``'intra'`` or ``'extra'``, the result of that check. Build a new substrate if
the geometry, padding, periodicity or subdivision changes. Do not edit the
geometry arrays in place.

To reuse the substrate in another session with the same Disimpy version,
save it after initialisation. Only load pickle files you trust.

.. code-block:: python

    import pickle

    with open("substrate.pkl", "wb") as file:
        pickle.dump(substrate, file, protocol=5)

    with open("substrate.pkl", "rb") as file:
        substrate = pickle.load(file)

With ``n_sv=None``, Disimpy chooses the grid when you call
``substrates.mesh``. It starts with a subvoxel side equal to the square root
of the mean triangle area. It limits the number of subvoxels according to
the number of triangles and the free GPU memory. The grid leaves space for
the simulation, but the number of walkers and measurements is unknown at
this stage. Each walker needs 8 bytes per measurement for the phases.

The grid affects the initial positions sampled inside or outside the mesh.
The grid can vary between runs on the same GPU if the free memory changes.
To repeat a seeded simulation, pass the original ``substrate.n_sv`` to
``substrates.mesh``.

For a custom grid, choose counts proportional to the voxel dimensions to
keep the subvoxels roughly cubic. Compare the default with a coarser and
a finer grid at the same time step and walker count. Finer grids can
reduce the number of triangles per subvoxel but increase the number of
subvoxels a step crosses. Doubling all three counts multiplies the number
of subvoxels by eight.

disimpy.utils
#############

.. automodule:: disimpy.utils
.. autofunction:: disimpy.utils.show_mesh
.. autofunction:: disimpy.utils.show_traj
.. autofunction:: disimpy.utils.vec2vec_rotmat
