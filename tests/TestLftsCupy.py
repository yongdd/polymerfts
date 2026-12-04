#!/usr/bin/env python3
"""L-FTS with the fields of the saddle search in GPU memory (CuPy), on the CUDA platform.

- The bindings take CuPy arrays where the saddle search gives them and answer with CuPy arrays:
  concentrations, Anderson mixing (also with its linear-response step) and Fourier multipliers
  equal those of NumPy arrays bit for bit, the mean within rounding (it sums on the GPU).
- Short runs with use_cupy true and false agree within rounding, with the same saddle
  iterations, for the compressors am, lr and lram, with smearing, a random copolymer and a
  compressible melt. With smearing the search amplifies rounding: there the paths differ by at
  most ten times what a change of the initial fields by one unit in the last place does to the
  host path. A run on the GPU repeats bit for bit, prints its iterations
  (verbose_level 2), and continued from a checkpoint it reproduces the uninterrupted run bit
  for bit.
- A search on the GPU that fails gives its NumericalError the fields as NumPy arrays.

Skipped without CuPy or the CUDA backend; fails in a CUDA build without a visible device.
"""

import atexit
import os
import shutil
import sys
import tempfile

os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
from scipy.io import loadmat
from polymerfts import _core, LFTS, NumericalError
from polymerfts.theory.propagator_solver import PropagatorSolver
from cuda_part import cuda_part_missing
from fts_checks import compare_files, exact_restart, quiet


def params_for(work_dir, steps, compressor="lram", use_cupy=True, verbose_level=0, **changes):
    params = {
        "nx": [16, 16], "lx": [3.0, 3.0], "chain_model": "continuous", "ds": 1/20,
        "segment_lengths": {"A": 1.0, "B": 1.0}, "chi_n": {"A,B": 15.0},
        "polymers": [{"volume_fraction": 1.0, "blocks": [{"type": "A", "length": 0.5}, {"type": "B", "length": 0.5}]}],
        "platform": "cuda", "use_cupy": use_cupy,
        "langevin": {"nbar": 10000, "dt": 8.0, "max_step": steps},
        "recording": {"dir": work_dir, "checkpoint_interval": 2, "sample_interval": 1, "statistics_save_interval": 2},
        "saddle": {"max_iter": 200, "tolerance": 1e-4},
        "compressor": {"name": compressor, "max_hist": 20, "start_error": 5e-1, "mix_min": 0.01, "mix_init": 0.01},
        "verbose_level": verbose_level,
    }
    params.update(changes)
    return params


def initial_fields():
    rng = np.random.default_rng(3)
    return {"A": rng.normal(0.0, 0.5, 256), "B": rng.normal(0.0, 0.5, 256)}


def run(root, name, cls=LFTS, fields=None, **options):
    sim = quiet(cls, params_for(os.path.join(root, name), 4, **options), random_seed=5)
    quiet(sim.run, initial_fields=initial_fields() if fields is None else fields)
    return sim


def fields_difference(root, left, right):
    """Largest difference of the fields that runs left and right wrote at step 4, relative to their
    largest magnitude."""
    a, b = (loadmat(os.path.join(root, name, "fields_000004.mat")) for name in (left, right))
    return max(np.max(np.abs(a[key] - b[key])) / np.max(np.abs(a[key])) for key in a if key.startswith("w_"))


def test_bindings(cupy):
    """CuPy arrays through the bindings against NumPy arrays."""
    solver = PropagatorSolver(nx=[16, 16], lx=[3.0, 3.0], ds=0.05, bond_lengths={"A": 1.0, "B": 1.0},
                              bc=["periodic"] * 4, chain_model="continuous", platform="cuda")
    solver.add_polymer(1.0, [["A", 0.5, 0, 1], ["B", 0.5, 1, 2]])
    rng = np.random.default_rng(7)
    w = {m: rng.normal(0.0, 5.0, 256) for m in ("A", "B")}
    solver.compute_propagators(w)
    solver.compute_concentrations()
    phi = {m: solver.get_concentration(m) for m in ("A", "B")}
    solver.compute_propagators({m: cupy.asarray(values) for m, values in w.items()})
    solver.compute_concentrations()
    for m in ("A", "B"):
        phi_gpu = solver.get_concentration(m, like=cupy.asarray(w[m]))
        assert isinstance(phi_gpu, cupy.ndarray) and np.array_equal(phi_gpu.get(), phi[m]), m
        assert type(solver.get_concentration(m)) is np.ndarray, m   # NumPy without a GPU array as like
    box = solver.computation_box
    assert np.isclose(box.mean(cupy.asarray(phi["A"])), box.mean(phi["A"]), rtol=1e-14, atol=0.0)

    multiplier = solver.fourier.set_multiplier(1.0 / (1.0 + solver.fourier.k_squared()))
    fields = np.stack([w["A"], w["B"]])
    for given in (w["A"], fields):
        result = solver.fourier.apply([(multiplier, cupy.asarray(given))])
        assert isinstance(result, cupy.ndarray) and result.shape == given.shape
        assert np.array_equal(result.get(), solver.fourier.apply([(multiplier, given)]))

    # The same iterations of two Anderson mixings, one on NumPy and one on CuPy arrays
    host, gpu = (solver.create_anderson_mixing(256, 5, 0.5, 0.01, 0.1) for _ in range(2))
    for iteration in range(4):
        current, deriv = rng.normal(0.0, 5.0, 256), rng.normal(0.0, 1.0, 256) / (iteration + 1)
        if iteration % 2:
            new = host.calculate_new_fields(current, deriv, 1.0, 0.1)
            new_gpu = gpu.calculate_new_fields(cupy.asarray(current), cupy.asarray(deriv), 1.0, 0.1)
        else:
            new = host.calculate_new_fields_linear_response(current, deriv, solver.fourier, multiplier, 1.0, 0.1)
            new_gpu = gpu.calculate_new_fields_linear_response(cupy.asarray(current), cupy.asarray(deriv),
                                                               solver.fourier, multiplier, 1.0, 0.1)
        assert isinstance(new_gpu, cupy.ndarray) and np.array_equal(new_gpu.get(), new), iteration


def test_runs(root):
    """Short runs with and without CuPy, determinism, verbose output, restart and errors."""
    cases = {"am": {"compressor": "am"}, "lr": {"compressor": "lr"}, "lram": {},
             "smearing": {"smearing": {"type": "gaussian", "a_int": 0.2}},
             "random": {"polymers": [
                 {"volume_fraction": 0.6, "blocks": [{"type": "A", "length": 0.5}, {"type": "B", "length": 0.5}]},
                 {"volume_fraction": 0.4, "blocks": [{"type": "R", "length": 1.0,
                                                      "monomer_fractions": {"A": 0.5, "B": 0.5}}]}]},
             "compressible": {"zeta_n": 100.0}}
    for case, options in cases.items():
        gpu = run(root, case + "_gpu", **options)
        host = run(root, case + "_host", use_cupy=False, **options)
        assert gpu.saddle.cupy is not None and host.saddle.cupy is None, case
        assert gpu.saddle.iterations == host.saddle.iterations, (case, gpu.saddle.iterations, host.saddle.iterations)
        rtol = 1e-10
        if case == "smearing":
            # Γ(k) is small at large k, where the LR step multiplies by 1/J(k): one unit in the last
            # place of the initial fields moves the host path by about 1e-6 of the fields (2026-12-04)
            nudged = {m: np.nextafter(values, np.inf) for m, values in initial_fields().items()}
            run(root, "smearing_nudged", fields=nudged, use_cupy=False, **options)
            rtol = 10 * fields_difference(root, "smearing_host", "smearing_nudged")
        for filename, prefixes in (("fields_000004.mat", ("w_",)), ("dH_000004.mat", ("",))):
            compare_files(os.path.join(root, case + "_gpu"), os.path.join(root, case + "_host"), filename, prefixes,
                          rtol=rtol)
        print("CuPy and NumPy fields agree:", case, gpu.saddle.iterations, "iterations, rtol %.0e" % rtol)

    run(root, "lram_again")
    for filename, prefixes in (("fields_000004.mat", ("w_",)), ("dH_000004.mat", ("H_", "dH_", "drift_"))):
        compare_files(os.path.join(root, "lram_gpu"), os.path.join(root, "lram_again"), filename, prefixes)
    run(root, "verbose", verbose_level=2)
    exact_restart(lambda name, steps, seed: quiet(LFTS, params_for(os.path.join(root, "restart", name), steps),
                                                  random_seed=seed),
                  lambda sim: sim.run(initial_fields=initial_fields()), 4, 2, {"fields_000004.mat": ("w_",)},
                  same_directory=True)

    class NanLFTS(LFTS):
        """An L-FTS whose concentrations are NaN once poisoned (after the response of LR is measured)."""
        poisoned = False

        def compute_concentrations(self, w_aux):
            phi, elapsed = super().compute_concentrations(w_aux)
            return ({m: values * np.nan for m, values in phi.items()} if self.poisoned else phi), elapsed

    sim = quiet(NanLFTS, params_for(os.path.join(root, "nan"), 4), random_seed=5)
    sim.poisoned = True
    try:
        quiet(sim.run, initial_fields=initial_fields())
    except NumericalError as error:
        assert all(type(values) is np.ndarray for values in error.fields.values()), error.fields
    else:
        raise AssertionError("NaN concentrations did not stop the run")


def main():
    if _core.build_info["cuda"] != "TRUE":
        print("SKIPPED: this build has no CUDA backend")
        return 77
    if cuda_part_missing():
        return 1
    try:
        import cupy
    except ImportError:
        print("SKIPPED: CuPy is not installed")
        return 77
    root = tempfile.mkdtemp(prefix="polymerfts_cupy_")
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    test_bindings(cupy)
    print("Bindings with CuPy arrays: OK")
    test_runs(root)
    print("L-FTS with CuPy: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
