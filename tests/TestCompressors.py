#!/usr/bin/env python3
"""LR and LRAM field compressors used outside an LFTS run.

Model problem: the residual of the imaginary field is linear and diagonal in
Fourier space, -dH/dw = J(k) (w* - w). With the exact J(k) one LR step lands
on w*; LRAM must equal Anderson mixing applied to the LR step; both must keep
the shape of their input, (M,) or (1, M); and LRAM must converge when J(k) is
only approximately known.

LRAM makes one call, AndersonMixing.calculate_new_fields_linear_response, which
keeps the fields on the GPU between the two steps. On every platform and in both
memory modes it must give the fields of the two steps done one after the other,
bit for bit, through simple and Anderson mixing and a wrapping history, for one
field and for two fields with a diagonal and with a 2 x 2 multiplier.
"""

import sys

import numpy as np

from polymerfts import LR, LRAM, PlatformSelector, PropagatorSolver
from cuda_part import cpu_platform, cuda_part_missing


def fused_matches_two_steps(failed):
    """calculate_new_fields_linear_response() against the linear-response step and Anderson mixing."""
    nx, lx = [6, 5, 4], [1.5, 1.2, 1.0]
    n = int(np.prod(nx))
    errors = (1.0, 0.5, 0.05, 0.04, 0.02, 0.03, 0.01, 0.008)   # simple mixing, then Anderson mixing
    for platform in PlatformSelector.avail_platforms():
        rng = np.random.default_rng(11)
        solver = PropagatorSolver(nx=nx, lx=lx, ds=0.1, bond_lengths={"A": 1.0}, bc=["periodic"]*6,
                                  chain_model="continuous", platform=platform)
        fourier = solver.fourier
        shape = tuple(fourier.coefficient_shape)
        diagonal = fourier.set_multiplier(1.0/(1.0 + rng.random(shape)))
        matrix = fourier.set_multiplier(rng.normal(size=(2, 2) + shape) + 1j*rng.normal(size=(2, 2) + shape))
        for reduced in (False, True):
            factory = PlatformSelector.create_factory(platform, reduced, "real")
            for n_fields, multiplier, name in ((1, diagonal, "one field"), (2, diagonal, "two fields, diagonal"),
                                               (2, matrix, "two fields, 2 x 2")):
                fused = factory.create_anderson_mixing(n_fields*n, 4, 1e-1, 0.1, 0.1)
                composed = factory.create_anderson_mixing(n_fields*n, 4, 1e-1, 0.1, 0.1)
                w = w_ref = rng.normal(size=n_fields*n)
                old_error = 1.0
                for step, error in enumerate(errors):
                    residual = rng.normal(size=n_fields*n)
                    w = fused.calculate_new_fields_linear_response(w, residual, fourier, multiplier, old_error, error)
                    w_lr = w_ref + np.reshape(fourier.apply([(multiplier, np.reshape(residual, (n_fields, n)))]), -1)
                    w_ref = composed.calculate_new_fields(w_lr, w_lr - w_ref, old_error, error)
                    old_error = error
                    if w.tobytes() != w_ref.tobytes():
                        failed.append(f"{platform}, reduce_memory={reduced}, {name}: the LRAM call differs from "
                                      f"the two steps at step {step}: max |diff| = {np.max(np.abs(w - w_ref)):.2e}")
                        break
        # A multiplier of another transform, and variables that are not whole fields, are refused
        other = PropagatorSolver(nx=nx, lx=lx, ds=0.1, bond_lengths={"A": 1.0}, bc=["periodic"]*6,
                                 chain_model="continuous", platform=platform).fourier
        am = PlatformSelector.create_factory(platform, False, "real").create_anderson_mixing(n, 4, 1e-1, 0.1, 0.1)
        for case, call in (("a multiplier of another transform",
                            lambda: am.calculate_new_fields_linear_response(np.zeros(n), np.zeros(n), other, diagonal, 1.0, 1.0)),
                           ("variables that are not whole fields",
                            lambda: PlatformSelector.create_factory(platform, False, "real").create_anderson_mixing(
                                n + 1, 4, 1e-1, 0.1, 0.1).calculate_new_fields_linear_response(
                                np.zeros(n + 1), np.zeros(n + 1), fourier, diagonal, 1.0, 1.0))):
            try:
                call()
            except Exception:
                pass
            else:
                failed.append(f"{platform}: {case} was not refused")
        print(f"LRAM call = LR step + Anderson mixing, bit for bit: {platform}")


def main():
    failed = []
    nx, lx = [8, 6, 4], [2.0, 1.5, 1.0]
    m = int(np.prod(nx))
    k2 = sum(np.meshgrid(*[(2*np.pi*np.fft.fftfreq(n, l/n))**2 for n, l in zip(nx[:-1], lx[:-1])]
                         + [(2*np.pi*np.fft.rfftfreq(nx[-1], lx[-1]/nx[-1]))**2], indexing="ij"))
    jk = 1.0 + k2                                       # J(k), positive
    rng = np.random.default_rng(5)
    w_star = rng.normal(size=m)

    def residual(w):
        """-dH/dw = J(k) (w* - w) for a flat or (1, M) field."""
        r = np.fft.irfftn(jk*np.fft.rfftn(np.reshape(w_star - np.ravel(w), nx)), nx, axes=tuple(range(len(nx))))
        return np.reshape(r, np.shape(w))

    factory = PlatformSelector.create_factory(cpu_platform(), False, "real")
    def anderson():
        return factory.create_anderson_mixing(m, 20, 1e-1, 0.1, 0.1)

    solver = PropagatorSolver(nx=nx, lx=lx, ds=0.1, bond_lengths={"A": 1.0}, bc=["periodic"]*6,
                              chain_model="continuous", platform=cpu_platform())

    # LR with the exact J(k) is exact in one step, for both shapes
    lr = LR(jk, fourier=solver.fourier)
    for w0 in (np.zeros(m), np.zeros((1, m))):
        w1 = lr.calculate_new_fields(w0, residual(w0), 1.0, 1.0)
        if np.shape(w1) != np.shape(w0) or not np.allclose(np.ravel(w1), w_star, atol=1e-12):
            failed.append(f"LR step for input shape {np.shape(w0)}")

    # LRAM = Anderson mixing of the LR step
    lr_approx = LR(0.8*jk, fourier=solver.fourier)
    w0 = rng.normal(size=(1, m))
    lram = LRAM(lr_approx, anderson())
    w_lram = lram.calculate_new_fields(w0, residual(w0), 1.0, 1.0)
    w_lr = lr_approx.calculate_new_fields(w0, residual(w0), 1.0, 1.0)
    w_ref = anderson().calculate_new_fields(w_lr, w_lr - w0, 1.0, 1.0)
    if np.shape(w_lram) != (1, m) or not np.allclose(np.ravel(w_lram), w_ref, rtol=0, atol=1e-14):
        failed.append("LRAM differs from Anderson mixing of the LR step")

    # LRAM converges with an approximate J(k), flat fields
    lram = LRAM(lr_approx, anderson())
    w, old_error = np.zeros(m), 1.0
    for it in range(50):
        r = residual(w)
        error = np.std(r)
        if error < 1e-10:
            break
        w = lram.calculate_new_fields(w, r, old_error, error)
        old_error = error
    if np.shape(w) != (m,) or not np.max(np.abs(w - w_star)) <= 1e-8:
        failed.append(f"LRAM did not converge: max |w - w*| = {np.max(np.abs(np.ravel(w) - w_star)):.2e} after {it} steps")

    fused_matches_two_steps(failed)

    for f in failed:
        print("FAILED:", f)
    if failed or cuda_part_missing():
        sys.exit(1)
    print(f"LR/LRAM: OK (LRAM converged in {it} steps)")


if __name__ == "__main__":
    main()
