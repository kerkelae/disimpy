"""Run the reference and benchmark scenarios and save the results.

Usage:

    python benchmarks/run.py OUTPUT.json [--scenarios NAME ...] [--n-walkers N]
    python benchmarks/run.py --compare NEW.json OLD.json

Each scenario records the signal, its standard error over the walkers, the
analytical reference signal if one exists, the substrate preparation time,
and the simulation times for summed and individual signals. The peak GPU
memory and the time per walker step refer to the individual signals. Warm-up
runs exclude kernel compilation. The comparison uses only scenarios with the
same numbers of walkers and time points and the same b-values, and it needs
results from the same GPU.
"""

import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from functools import partial

import numpy as np

from disimpy import gradients, simulations, substrates

TEST_DATA = os.path.join(os.path.dirname(__file__), "..", "tests", "data")
DIFFUSIVITY = 2e-9
N_T = 1000
N_WALKERS = 10_000
SEED = 123


def pgse(T, n_on, n_off):
    """Return a PGSE gradient along x with 100 b-values and its time step."""
    gradient = np.zeros((1, int(round(T * 1e4)), 3))
    gradient[0, 1:n_on, 0] = 1
    gradient[0, -n_off:-1, 0] = -1
    bvals = np.linspace(1, 3e9, 100)
    gradient = np.repeat(gradient, len(bvals), axis=0)
    dt = T / (gradient.shape[1] - 1)
    gradient, dt = gradients.interpolate_gradient(gradient, dt, N_T)
    return gradients.set_b(gradient, dt, bvals), dt, bvals


def load_mesh(path):
    with np.load(path) as mesh:
        return mesh["vertices"], mesh["faces"]


def icosphere(n_subdivisions):
    """Return the vertices and faces of a unit icosphere."""
    t = (1 + 5**0.5) / 2
    vertices = np.array(
        [
            [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
            [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
            [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
        ],
        dtype=float,
    )  # fmt: skip
    faces = np.array(
        [
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ]
    )  # fmt: skip
    for _ in range(n_subdivisions):
        edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        edges, inverse = np.unique(edges, axis=0, return_inverse=True)
        midpoints = len(vertices) + inverse.reshape(-1, 3)
        vertices = np.vstack((vertices, vertices[edges].mean(axis=1)))
        a, b, c = faces.T
        ab, bc, ca = midpoints.T
        faces = np.concatenate(
            [np.stack(f, axis=1) for f in
             ((a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))]
        )  # fmt: skip
    return vertices / np.linalg.norm(vertices, axis=1)[:, None], faces


def sphere_lattice(n_per_axis, n_subdivisions=3, spacing=10e-6, radius=4e-6):
    """Return a periodic mesh substrate of a cubic lattice of spheres."""
    sphere_vertices, sphere_faces = icosphere(n_subdivisions)
    centres = (np.indices((n_per_axis,) * 3).reshape(3, -1).T + 0.5) * spacing
    vertices = (radius * sphere_vertices[None] + centres[:, None]).reshape(-1, 3)
    faces = (
        sphere_faces[None]
        + len(sphere_vertices) * np.arange(len(centres))[:, None, None]
    ).reshape(-1, 3)
    padding = spacing / 2 - radius * sphere_vertices.max(axis=0)
    return substrates.mesh(vertices, faces, True, padding=padding, quiet=True)


def misst(name):
    return np.loadtxt(os.path.join(TEST_DATA, f"misst_{name}.txt"))


def scenarios():
    """Return the scenarios as a dictionary of argument dictionaries."""
    long_pulse = partial(pgse, 70e-3, 300, 300)  # delta = 30 ms, DELTA = 40 ms
    short_pulse = partial(pgse, 41e-3, 10, 10)  # delta = 1 ms, DELTA = 40 ms
    cylinder_mesh = partial(
        load_mesh, os.path.join(TEST_DATA, "cylinder_mesh_closed.npz")
    )

    def free_ref(bvals):
        return np.exp(-bvals * DIFFUSIVITY)

    return {
        "free": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.free(),
            reference=free_ref,
        ),
        "sphere_long_pulse": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.sphere(5e-6),
            reference=lambda _: misst(
                "sphere_signal_smalldelta_30ms_bigdelta_40ms_radius_5um"
            ),
        ),
        "sphere_short_pulse": dict(
            gradient=short_pulse,
            substrate=lambda: substrates.sphere(5e-6),
            reference=lambda _: misst(
                "sphere_signal_smalldelta_1ms_bigdelta_40ms_radius_5um"
            ),
        ),
        "cylinder_long_pulse": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.cylinder(5e-6, np.array([0, 0, 1.0])),
            reference=lambda _: misst(
                "cylinder_signal_smalldelta_30ms_bigdelta_40ms_radius_5um"
            ),
        ),
        "cylinder_short_pulse": dict(
            gradient=short_pulse,
            substrate=lambda: substrates.cylinder(5e-6, np.array([0, 0, 1.0])),
            reference=lambda _: misst(
                "cylinder_signal_smalldelta_1ms_bigdelta_40ms_radius_5um"
            ),
        ),
        "ellipsoid_isotropic": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.ellipsoid(np.full(3, 5e-6)),
            reference=lambda _: misst(
                "sphere_signal_smalldelta_30ms_bigdelta_40ms_radius_5um"
            ),
        ),
        "ellipsoid_anisotropic": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.ellipsoid(
                np.array([10e-6, 5e-6, 2.5e-6]),
                np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]),
            ),
            reference=None,
        ),
        "mesh_periodic": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.mesh(
                *cylinder_mesh(), True, init_pos="intra", quiet=True
            ),
            reference=lambda _: misst(
                "cylinder_signal_smalldelta_30ms_bigdelta_40ms_radius_5um"
            ),
        ),
        "mesh_non_periodic": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.mesh(
                *cylinder_mesh(),
                False,
                init_pos="intra",
                n_sv=np.array([10, 10, 25]),
                quiet=True,
            ),
            reference=lambda _: misst(
                "cylinder_signal_smalldelta_30ms_bigdelta_40ms_radius_5um"
            ),
        ),
        "mesh_permeable": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.mesh(
                *cylinder_mesh(),
                True,
                init_pos="intra",
                quiet=True,
                permeability=3.3e-5,
            ),
            reference=None,
        ),
        "mesh_neuron": dict(
            gradient=long_pulse,
            substrate=lambda: substrates.mesh(
                *load_mesh(os.path.join(TEST_DATA, "neuron_mesh.npz")),
                True,
                init_pos="intra",
                quiet=True,
            ),
            reference=None,
        ),
        **{
            f"mesh_lattice_{n**3 * 1280}": dict(
                gradient=long_pulse,
                substrate=lambda n=n: sphere_lattice(n),
                reference=None,
            )
            for n in (2, 4)
        },
    }


class PeakMemory:
    """Poll `nvidia-smi` for the peak GPU memory of this process."""

    def __enter__(self):
        self.peak, self.running = 0, True
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        return self

    def poll(self):
        command = [
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ]
        while self.running:
            for line in subprocess.run(
                command, capture_output=True, text=True
            ).stdout.splitlines():
                pid, memory = line.split(",")
                if int(pid) == os.getpid():
                    self.peak = max(self.peak, int(memory))
            time.sleep(0.05)

    def __exit__(self, *_):
        self.running = False
        self.thread.join()


def run(name, scenario, n_walkers):
    gradient, dt, bvals = scenario["gradient"]()
    start = time.perf_counter()
    substrate = scenario["substrate"]()
    t_prepare = time.perf_counter() - start
    simulate = partial(
        simulations.simulation,
        diffusivity=DIFFUSIVITY,
        dt=dt,
        substrate=substrate,
        seed=SEED,
        quiet=True,
    )
    for all_signals in (False, True):
        simulate(1000, gradient=gradient[:, :100], all_signals=all_signals)
    with PeakMemory() as memory:
        start = time.perf_counter()
        walker_signals = simulate(n_walkers, gradient=gradient, all_signals=True)
        t_simulate = time.perf_counter() - start
    start = time.perf_counter()
    summed = simulate(n_walkers, gradient=gradient)
    t_sum = time.perf_counter() - start
    np.testing.assert_allclose(
        summed, np.nansum(walker_signals, axis=1), rtol=1e-12, atol=1e-14 * n_walkers
    )
    n_finite = np.sum(np.all(np.isfinite(walker_signals), axis=0))
    signals = np.nanmean(walker_signals, axis=1)
    standard_errors = np.nanstd(walker_signals, axis=1) / np.sqrt(n_finite)
    result = dict(
        n_walkers=n_walkers,
        n_finite=int(n_finite),
        n_t=gradient.shape[1],
        n_triangles=len(substrate.faces) if substrate.type == "mesh" else 0,
        t_prepare=t_prepare,
        t_simulate=t_simulate,
        t_sum=t_sum,
        peak_memory_mib=memory.peak,
        bvals=bvals.tolist(),
        signals=signals.tolist(),
        standard_errors=standard_errors.tolist(),
    )
    if substrate.type == "mesh":
        result["n_sv"] = substrate.n_sv.tolist()
    if scenario["reference"] is not None:
        reference = scenario["reference"](bvals)
        result["reference"] = reference.tolist()
        result["max_abs_error"] = float(np.max(np.abs(signals - reference)))
    print(
        f"{name}: prepare {t_prepare:.4f} s, sum {t_sum:.4f} s, "
        f"individual {t_simulate:.4f} s, {n_finite}/{n_walkers} finite walkers "
        f"({step_time(result):.2f} ns per walker step), {memory.peak} MiB, "
        f"max error {result.get('max_abs_error', np.nan):.4f}",
        flush=True,
    )
    return result


def environment():
    from importlib.metadata import PackageNotFoundError, version

    try:
        from numba_cuda_mlir import cuda
    except ImportError:
        from numba import cuda

    device = cuda.get_current_device()
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        cwd=os.path.dirname(simulations.__file__),
    ).stdout.strip()
    versions = {}
    for package in ("numpy", "numba", "numba-cuda", "numba-cuda-mlir", "scipy"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            pass
    return dict(
        gpu=device.name.decode() if isinstance(device.name, bytes) else device.name,
        compute_capability=list(device.compute_capability),
        driver=smi,
        python=platform.python_version(),
        commit=commit,
        **versions,
    )


def step_time(result):
    """Return the simulation time for each walker step in ns."""
    return result["t_simulate"] / (result["n_walkers"] * (result["n_t"] - 1)) * 1e9


def compare(new_path, old_path):
    """Print the timing ratios and the largest statistical differences."""
    with open(new_path) as f:
        new = json.load(f)
    with open(old_path) as f:
        old = json.load(f)
    if new["environment"]["gpu"] != old["environment"]["gpu"]:
        sys.exit("The results must be from the same GPU.")
    for key in sorted(new["environment"].keys() | old["environment"].keys()):
        if new["environment"].get(key) != old["environment"].get(key):
            print(
                f"{key}: {new['environment'].get(key)} "
                f"(was {old['environment'].get(key)})"
            )
    new, old = new["scenarios"], old["scenarios"]
    for name in sorted(new.keys() | old.keys()):
        if name not in new or name not in old:
            print(f"{name}: only in {new_path if name in new else old_path}")
            continue
        a, b = new[name], old[name]
        different = [key for key in ("n_walkers", "n_t", "bvals") if a[key] != b[key]]
        if different:
            print(f"{name}: not compared, different {', '.join(different)}")
            continue
        z = np.abs(np.subtract(a["signals"], b["signals"])) / np.hypot(
            a["standard_errors"], b["standard_errors"]
        )
        print(
            f"{name}: max |z| {np.max(z):.2f}, "
            f"finite walkers {a['n_finite']} (was {b['n_finite']}), "
            f"prepare {a['t_prepare']:.4f} s (was {b['t_prepare']:.4f} s), "
            f"individual speed-up {b['t_simulate'] / a['t_simulate']:.2f}, "
            f"{step_time(a):.2f} ns per walker step (was {step_time(b):.2f} ns), "
            f"memory {a['peak_memory_mib']} MiB (was {b['peak_memory_mib']} MiB)"
        )
        if "t_sum" in a and "t_sum" in b:
            print(f"{name}: summed speed-up {b['t_sum'] / a['t_sum']:.2f}")


if __name__ == "__main__":
    selected = scenarios()
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("output", nargs="?")
    group.add_argument("--compare", nargs=2, metavar=("NEW", "OLD"))
    parser.add_argument("--scenarios", nargs="*", choices=selected)
    parser.add_argument("--n-walkers", type=int, default=N_WALKERS)
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
        sys.exit()
    if args.scenarios:
        selected = {name: selected[name] for name in args.scenarios}
    results = dict(environment=environment(), scenarios={})
    if any(name.startswith("mesh_") for name in selected):
        sphere_lattice(1, n_subdivisions=1)  # Include the scan across GPU blocks
    for name, scenario in selected.items():
        results["scenarios"][name] = run(name, scenario, args.n_walkers)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=1)
