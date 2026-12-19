# AGENTS.md

Disimpy simulates diffusion-weighted MR signals with Monte Carlo random walks
on NVIDIA GPUs.

During v0.4.0 development, read `PLAN.md` before you start work.

## Layout

- `disimpy/gradients.py`: gradient arrays, q-vectors, and b-values.
- `disimpy/substrates.py`: free, sphere, cylinder, ellipsoid, and mesh
  substrates.
- `disimpy/simulations.py`: the `simulation` function and the CUDA kernels.
- `disimpy/utils.py`: rotations and plots.
- `disimpy/data/`: meshes for the tutorial.
- `tests/`: tests. `tests/data/`: test data.
- `docs/source/`: Sphinx documentation and notebooks.
- `benchmarks/`: reference and benchmark scenarios, and their results.
- `paper/`: the JOSS paper.
- `RELEASING.md`: the release steps.

Update this file when the layout or the commands change.

## Commands

- Install: `pip install -e ".[cu13]" --group dev` (or `cu12`)
- Test: `python -m pytest`
- Lint and format: `ruff check .` and `ruff format .`
- `test_simulations.py` needs a physical NVIDIA GPU. The other tests run on a
  CPU.
- Benchmark: `python benchmarks/run.py OUTPUT.json`, then
  `python benchmarks/run.py --compare OUTPUT.json benchmarks/results/main.json`.
  Select scenarios with `--scenarios NAME ...` and the number of walkers with
  `--n-walkers N`. The comparison needs results from the same GPU.

## Rules

- Write in British English.
- Do not mention AI tools or assistants (for example, Claude or Codex) in code,
  comments, documentation, commit messages, branch names, or pull requests.
  Do not add AI attribution or co-author trailers.
- Use FP64 for all floating-point computation on the host and on the GPU.
- Use SI units.
- Keep the code simple. Use array operations. Do not add abstractions or
  helper functions for trivial code. Add a comment only when the code cannot
  explain itself.
- Do not add a dependency without a clear need.
- Justify each change to the public API or to an algorithm in the pull request.
- Seeded results can change. Show that the new results are correct.
- Run all tests on a physical NVIDIA GPU before you request a review. CI
  does not run `tests/test_simulations.py`.
- Support each performance claim with measurements before and after the change
  on the same GPU, and with a numerical regression check.

## Conventions

These are the target conventions for v0.4.0. `PLAN.md` lists the code that
does not follow them yet.

Terms:

- walker: a random walker. Do not use spin, particle, or point for a walker.
- triangle: one element of a mesh. `faces` is the integer array of the vertex
  indices of the triangles.
- time point: one sample of a gradient array. time step: the interval `dt`.
- measurement, b-value, q-vector, semiaxes, subvoxel.

Array sizes: `n_walkers`, `n_measurements`, `n_t` (time points),
`n_vertices`, `n_triangles`.

Shapes (the xyz axis is always the last axis):

- `gradient`: `(n_measurements, n_t, 3)`, T/m.
- `positions`: `(n_walkers, 3)`, m.
- `signals`: `(n_measurements,)`. Signals of all walkers:
  `(n_measurements, n_walkers)`.
- `vertices`: `(n_vertices, 3)`, m. `faces`: `(n_triangles, 3)`.
- Rotation matrices: `(3, 3)`. They rotate from the substrate frame to the lab
  frame.

Data types: `float64` for real values, `int64` for indices, `bool` for masks.

Docstrings: numpydoc. A private function has a one-line summary. A public
function also has `Parameters` and `Returns` sections that give the type, the
shape, and the unit. Write types as `numpy.ndarray`, `float`, `int`, `bool`,
and `str`. Make each underline the same length as its heading.

Errors: raise `TypeError` for a wrong type and `ValueError` for a wrong value.
Use f-strings, for example `` f"`n_walkers` must be a positive integer." ``.
End the message with a full stop. Do not put array contents in the message.
Give each warning a category and `stacklevel=2`.

## Git and pull requests

- During v0.4.0 development, branch from `release/v0.4.0` and open pull
  requests into it.
- Use lowercase kebab-case branch names that describe the change, for example
  `fix-time-grid`.
- Put one topic in each pull request. Write commit subjects in the imperative
  mood.
- Write pull request descriptions in simplified technical English (ASD-STE100
  style): short sentences, active voice, one statement in each sentence. dMRI
  terms are permitted. Use the sections Summary, Changes, and Verification.
