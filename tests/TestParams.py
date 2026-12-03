#!/usr/bin/env python3
"""Parameter handling of SCFT, LFTS and CLFTS.

Builds the three simulation classes on the CPU with tiny grids and checks
that the parameter dictionary is read as documented: defaults, chi N
completion, random copolymers, no modification of the user's dictionary,
and ValidationError for invalid input. The top-level keys: a key given as None
is absent, the options of other methods are ignored with one warning at the
caller's line without checking them, L-FTS and CL-FTS refuse axis_ordering,
an option of an earlier release (stress_interval, fts_consistent_energy) is
ignored with one warning, and a key that no method reads is refused, as is a key
that a section of the method, a polymer, a block or a point ion does not take. SCFT
refuses an axis_ordering that does not name each axis of nx once.
"""

import sys
import copy
import os
import tempfile
import io
import contextlib
import warnings
import numpy as np

from polymerfts import SCFT, LFTS, CLFTS, ValidationError, NumericalError, PlatformSelector
from polymerfts.utils.validation import parse_chi_n, validate_scft_params
from fts_checks import cpu_platform, scft_parameters, silenced


def lfts_params():
    """The system of scft_parameters() with the options of L-FTS, without the optimizer and relax_cell of
    SCFT, which L-FTS ignores."""
    params = scft_parameters()
    del params["optimizer"], params["relax_cell"]
    params.update({
        "langevin": {"nbar": 10000, "dt": 8.0, "max_step": 10},
        "compressor": {"name": "am", "max_hist": 20, "start_error": 1e-1, "mix_min": 0.1, "mix_init": 0.1},
        "saddle": {"max_iter": 100, "tolerance": 1e-4},
        "recording": {"dir": "data", "checkpoint_interval": 10, "sample_interval": 1, "statistics_save_interval": 10},
        "verbose_level": 1,
    })
    return params


def clfts_params(params=None):
    """A copy of params (by default lfts_params()) without the compressor and saddle of L-FTS,
    which CL-FTS ignores."""
    params = copy.deepcopy(lfts_params() if params is None else params)
    del params["compressor"], params["saddle"]
    return params


def build(cls, params):
    """Construct quietly (the constructors print the simulation summary)."""
    with silenced():
        return cls(params)


def expect_error(cls, params, what, message=""):
    """Constructing cls with params raises a ValidationError whose message contains message."""
    try:
        build(cls, params)
    except ValidationError as error:
        if message in str(error):
            return True
        print(f"FAILED: the ValidationError of {what} does not name {message!r}: {error}")
        return False
    print(f"FAILED: {what} did not raise ValidationError")
    return False


def expect_ignored(cls, params, what, key):
    """Constructing cls with params succeeds with one warning that names the ignored key."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            build(cls, params)
        except ValidationError as error:
            print(f"FAILED: {what} raised {error}")
            return False
    if any("ignores the options of other methods" in str(w.message) and key in str(w.message) for w in caught):
        return True
    print(f"FAILED: {what} gave no warning naming {key!r}")
    return False


def check_none_keys():
    """A top-level key given as None is the same as an absent key, for every option of every method: the
    method takes its default (options that refused None before, as platform, dynamic_stabilization and
    the convergence options of SCFT, among them) or reports a required key as missing. The None of
    another method's key is no option to warn about, and the None of an alias does not conflict with
    its other name."""
    ok = True
    absent = {"platform": None, "zeta_n": None, "smearing": None, "angles": None, "bc": None,
              "numerical_method": None, "reduce_memory": None, "aggregate_propagator_computation": None}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        given = {**scft_parameters(), **absent, "max_iter": None, "tolerance": None, "stress_scale": None,
                 "crystal_system": None, "space_group": None, "axis_ordering": None,
                 "langevin": None, "wtmd": None, "dynamic_stabilization": None}
        params = validate_scft_params(given)
        given["platform"] = cpu_platform()
        scft = build(SCFT, given)
        lfts = build(LFTS, {**lfts_params(), **absent, "platform": cpu_platform(), "wtmd": None,
                            "relax_cell": None, "axis_ordering": None, "electrostatics": None,
                            "dynamic_stabilization": None})
        clfts = build(CLFTS, {**clfts_params(), **absent, "platform": cpu_platform(), "electrostatics": None,
                              "dynamic_stabilization": None, "saddle": None, "max_iter": None})
    if caught:
        print(f"FAILED: None values gave warnings: {[str(w.message) for w in caught]}")
        ok = False
    if set(params) != set(scft_parameters()) - {"platform"}:
        print(f"FAILED: the keys given as None stay in the SCFT input: {sorted(params)}")
        ok = False
    expected = (2000, 1e-8, 1, 0.0, 100.0)
    actual = (scft.max_iter, scft.tolerance, scft.cell.stress_scale, clfts.alpha_ds, clfts.zeta_n)
    if actual != expected or lfts.zeta_n is not None or not lfts.prop_solver.aggregate_propagator_computation:
        print(f"FAILED: the defaults of options given as None: {actual}, L-FTS zeta_n {lfts.zeta_n}")
        ok = False
    for cls, params, key, message in (
            (SCFT, scft_parameters(), "relax_cell", "Missing required parameter for SCFT: 'relax_cell'"),
            (SCFT, scft_parameters(), "optimizer", "Missing required parameter for SCFT: 'optimizer'"),
            (LFTS, lfts_params(), "langevin", "Missing required parameter: 'langevin'"),
            (CLFTS, clfts_params(), "nx", "Missing required parameter: 'nx'")):
        ok &= expect_error(cls, {**params, key: None}, f"{cls.__name__} with {key} None", message)
    for given in ({"alpha_ds": None, "dynamic_stabilization": 0.05}, {"alpha_ds": 0.05, "dynamic_stabilization": None}):
        if build(CLFTS, {**clfts_params(), **given}).alpha_ds != 0.05:
            print(f"FAILED: dynamic stabilization of {given}")
            ok = False
    return ok


def check_ignored_keys():
    """The options of other methods: one warning per construction that lists all of them, at the line
    that builds the simulation (here in build()); their sections are not checked. L-FTS and CL-FTS
    refuse axis_ordering, which would reorder the shared nx, lx, bc and angles."""
    ok = True
    invalid = {SCFT: {"langevin": "x", "saddle": 3, "wtmd": {"ell": -1}, "dynamic_stabilization": "fast"},
               LFTS: {"optimizer": 3, "space_group": "Im-3m", "stress_scale": "fast", "dynamic_stabilization": -1},
               CLFTS: {"saddle": "x", "compressor": {"name": "foo"}, "wtmd": {"ell": -1}, "relax_cell": "yes"}}
    for cls, params in ((SCFT, scft_parameters()), (LFTS, lfts_params()), (CLFTS, clfts_params())):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                build(cls, {**params, **invalid[cls]})
            except ValidationError as error:
                print(f"FAILED: {cls.__name__} checked an option of another method: {error}")
                ok = False
                continue
        ignored = [w for w in caught if "ignores the options of other methods" in str(w.message)]
        if len(ignored) != 1 or not all(f"{key} (" in str(ignored[0].message) for key in invalid[cls]):
            print(f"FAILED: {cls.__name__} warned {[str(w.message) for w in ignored]} about {list(invalid[cls])}")
            ok = False
        elif os.path.realpath(ignored[0].filename) != os.path.realpath(__file__):
            print(f"FAILED: the warning of {cls.__name__} points at {ignored[0].filename}:{ignored[0].lineno}")
            ok = False
    for cls, params in ((LFTS, lfts_params()), (CLFTS, clfts_params())):
        for ordering in (["b", "a", "c"], ["a", "b", "c"]):
            ok &= expect_error(cls, {**params, "axis_ordering": ordering}, f"{cls.__name__} with axis_ordering",
                               "'axis_ordering' is supported in SCFT only")
    return ok


def check_chi_n_pairs():
    """A malformed chi_n pair is refused, a pair of names with underscores is read in each of its three
    spellings, and an ambiguous underscore pair is refused."""
    for bad in ("A,B,C", "A", "A,,B"):
        try:
            parse_chi_n({bad: 10.0}, {"A": 1.0, "B": 1.0, "C": 1.0})
            raise AssertionError(f"Malformed pair {bad} was accepted")
        except ValidationError:
            pass
    names = {"A_a": 1.0, "B_b": 1.0}
    for pair in ("A_a,B_b", "B_b/A_a", "A_a_B_b"):
        assert parse_chi_n({pair: 10.0}, names) == {"A_a,B_b": 10.0}
    try:
        parse_chi_n({"A_B_C": 10.0}, dict.fromkeys(("A", "A_B", "B_C", "C"), 1.0))
        raise AssertionError("Ambiguous underscore pair was accepted")
    except ValidationError:
        pass
    return True


def check_angles():
    """Angles of absent dimensions are refused, L-FTS and CL-FTS refuse bad angles with the message of
    SCFT (validate_system_params), and no angles give an orthorhombic cell."""
    ok = True
    for nx, angles in (([16], [90, 90, 60]), ([8, 8], [120, 90, 90])):
        p = scft_parameters(); p.update(nx=nx, lx=[4.0]*len(nx), angles=angles)
        ok &= expect_error(SCFT, p, "angles involving absent dimensions")
    # L-FTS and CL-FTS refuse bad angles with the message of SCFT (validate_system_params)
    for nx, angles in (([8, 8], [120, 90, 90]), ([8, 8, 8], [90, 90])):
        messages = []
        for cls, p in ((SCFT, scft_parameters()), (LFTS, lfts_params()), (CLFTS, clfts_params())):
            p.update(nx=nx, lx=[4.0]*len(nx), angles=angles)
            try:
                build(cls, p)
                messages.append(None)
            except ValidationError as error:
                messages.append(str(error))
        if None in messages or len(set(messages)) != 1:
            print(f"FAILED: angles {angles} for nx {nx}: {messages}")
            ok = False
    for angles in (None, []):
        p = scft_parameters(); p.update(nx=[8, 8], lx=[4.0, 4.0], angles=angles)
        assert build(SCFT, p).cell.crystal_system == "Orthorhombic"
    return ok


def check_nan_mass_error():
    """A NaN mass error raises, rather than pass the comparison to the tolerance: a numerical failure,
    not an input error. L-FTS checks the concentrations of each saddle-point search, CL-FTS those of
    each computation."""
    for cls in (LFTS, CLFTS):
        sim = build(cls, lfts_params() if cls is LFTS else clfts_params())
        sim.prop_solver.mean = lambda value: np.nan
        w_aux = np.zeros((2, sim.prop_solver.n_grid))
        try:
            with silenced():
                if cls is LFTS:
                    sim.saddle.solve(w_aux)
                else:
                    sim.compute_concentrations(w_aux)
            raise AssertionError(f"{cls.__name__} accepted NaN mass error")
        except NumericalError as error:
            if cls is LFTS and "Material conservation" not in str(error):
                raise AssertionError(f"LFTS: expected the material conservation check, got: {error}")
    return True


def check_verbose_level_zero():
    """An L-FTS run with verbose_level 0 prints no Langevin steps."""
    p = lfts_params(); p["verbose_level"] = 0; p["langevin"]["max_step"] = 1
    sim = build(LFTS, p)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        sim.run(initial_fields={m: np.zeros(sim.prop_solver.n_grid) for m in ("A", "B")})
    assert not any(line.startswith("Langevin step:") for line in output.getvalue().splitlines())
    return True


def check_discrete_method():
    """The default numerical method of discrete chains is ps."""
    p = scft_parameters(); p["chain_model"] = "discrete"
    assert build(SCFT, p).prop_solver.numerical_method == "ps"
    return True


def check_absent_composition_mode():
    """A fully absent composition mode has a finite zero step size and remains fixed through CL-FTS,
    also when the initial fields contain that mode."""
    p = lfts_params(); p["chi_n"] = {"A,B": 0.0}; p["verbose_level"] = 0
    p["langevin"].update(max_step=2, dt=0.01)
    lfts = build(LFTS, p)
    assert np.all(np.isfinite(lfts.dt_scaling))
    assert np.all(lfts.dt_scaling[lfts.mpt.aux_fields_dropped_idx] == 0)
    sim = build(CLFTS, clfts_params(p))
    assert sim.mpt.aux_fields_dropped_idx and np.all(np.isfinite(sim.dt_scaling))
    assert np.all(sim.dt_scaling[sim.mpt.aux_fields_dropped_idx] == 0)
    compute = sim.compute_concentrations
    snapshots = []
    def capture(w_aux):
        snapshots.append(w_aux.copy())
        return compute(w_aux)
    sim.compute_concentrations = capture
    rng = np.random.default_rng(51)
    with silenced():
        sim.run(initial_fields={m: rng.normal(0, 5, sim.prop_solver.n_grid) for m in ("A", "B")})
    assert len(snapshots) == 3
    for w_aux in snapshots:
        for i in sim.mpt.aux_fields_dropped_idx:
            np.testing.assert_allclose(w_aux[i], sim.mpt._vector_large_s[i]/2, rtol=0, atol=1e-12)
    return True


def check_scft_options():
    """The defaults of SCFT, and explicit options that reach the solver."""
    ok = True
    calc = build(SCFT, scft_parameters())
    checks = {
        "max_iter": calc.max_iter == 2000,
        "tolerance": calc.tolerance == 1e-8,
        "stress_scale": calc.cell.stress_scale == 1,
        "zeta_n": calc.zeta_n is None,
        "space_group": calc.sg is None,
        "monomer_types": calc.monomer_types == ["A", "B"],
        "chi_n": calc.chi_n == {"A,B": 15.0},
        "blocks_input": calc.polymers[0]["blocks_input"] == [["A", 0.5, 0, 1], ["B", 0.5, 1, 2]],
        "platform": calc.prop_solver.platform == cpu_platform(),
        "numerical_method": calc.prop_solver.numerical_method == "rqm4",
        "crystal_system": calc.cell.crystal_system == "Orthorhombic" and calc.cell.lx_reduced_indices == [0, 1, 2],
    }
    for name, passed in checks.items():
        if not passed:
            print(f"FAILED: SCFT default {name}")
            ok = False

    # explicit options reach the solver
    params = scft_parameters()
    params.update({"max_iter": 10, "tolerance": 1e-5, "stress_scale": 2.0,
                   "zeta_n": 100.0, "numerical_method": "rk2",
                   "crystal_system": "Cubic", "relax_cell": True})
    calc = build(SCFT, params)
    if not (calc.max_iter == 10 and calc.tolerance == 1e-5
            and calc.cell.stress_scale == 2.0 and calc.zeta_n == 100.0
            and calc.prop_solver.numerical_method == "rk2"
            and calc.cell.lx_reduced_indices == [0] and calc.cell.lx_full_indices == [0, 0, 0]):
        print("FAILED: SCFT explicit options")
        ok = False
    return ok


def check_chi_n_completion():
    """chi N completion and sorted monomer types (through L-FTS)."""
    ok = True
    params = lfts_params()
    params["segment_lengths"] = {"C": 1.0, "A": 1.0, "B": 1.0}
    params["chi_n"] = {"B,A": 15.0, "A,C": 5.0}
    sim = build(LFTS, params)
    if not (sim.monomer_types == ["A", "B", "C"] and sim.chi_n == {"A,B": 15.0, "A,C": 5.0, "B,C": 0.0}):
        print("FAILED: chi_n completion", sim.chi_n)
        ok = False
    return ok


def check_random_copolymer():
    """A random copolymer: effective segment length and fractions."""
    ok = True
    params = scft_parameters()
    params["segment_lengths"] = {"A": 1.0, "B": 2.0}
    params["polymers"] = [{
        "volume_fraction": 1.0,
        "blocks": [{"type": "R", "length": 1.0, "monomer_fractions": {"A": 0.5, "B": 0.5}}],
    }]
    calc = build(SCFT, params)
    if not (np.isclose(calc.segment_lengths["R"], np.sqrt(0.5 * 1.0 + 0.5 * 4.0))
            and calc.random_fraction == {"R": {"A": 0.5, "B": 0.5}}
            and calc.monomer_types == ["A", "B"]):
        print("FAILED: random copolymer", calc.segment_lengths, calc.random_fraction)
        ok = False
    return ok


def check_input_unchanged():
    """The constructors leave the user's dictionary unchanged."""
    ok = True
    for cls, params in ((SCFT, scft_parameters()), (LFTS, lfts_params()), (CLFTS, clfts_params())):
        snapshot = copy.deepcopy(params)
        build(cls, params)
        if params != snapshot:
            print(f"FAILED: {cls.__name__} modified its input dictionary")
            ok = False
    return ok


def check_langevin_options():
    """L-FTS and CL-FTS read their own options."""
    ok = True
    sim = build(LFTS, lfts_params())
    if not (sim.langevin["nbar"] == 10000 and "sigma" in sim.langevin and sim.saddle.settings["max_iter"] == 100
            and sim.recording["dir"] == "data" and sim.verbose_level == 1 and sim.wtmd is None
            and sim.zeta_n is None):
        print("FAILED: LFTS options")
        ok = False
    params = clfts_params()
    params.update({"dynamic_stabilization": 0.05})
    sim = build(CLFTS, params)
    if not (sim.alpha_ds == 0.05 and sim.zeta_n == 100.0 and sim.prop_solver.field_type == "complex"):
        print("FAILED: CLFTS options", sim.alpha_ds, sim.zeta_n)
        ok = False
    params = clfts_params(); params.update({"alpha_ds": 0.02})
    if build(CLFTS, params).alpha_ds != 0.02:
        print("FAILED: CLFTS alpha_ds alias")
        ok = False
    return ok


def check_invalid_input():
    """Invalid input raises ValidationError."""
    ok = True
    params = scft_parameters(); params["polymers"][0]["volume_fraction"] = 0.5
    ok &= expect_error(SCFT, params, "volume fractions not summing to 1")
    params = scft_parameters(); params["chi_n"] = {"A,Z": 1.0}
    ok &= expect_error(SCFT, params, "chi_n with unknown monomer")
    params = scft_parameters(); del params["chain_model"]
    ok &= expect_error(SCFT, params, "missing chain_model")
    params = scft_parameters(); params["lx"] = [4.0, 4.0]
    ok &= expect_error(SCFT, params, "nx/lx length mismatch")
    params = scft_parameters(); params["ds"] = -0.1
    ok &= expect_error(SCFT, params, "negative ds")
    params = lfts_params(); del params["langevin"]
    ok &= expect_error(LFTS, params, "LFTS without langevin")
    params = lfts_params(); del params["saddle"]
    ok &= expect_error(LFTS, params, "LFTS without saddle")
    params = scft_parameters(); del params["optimizer"]
    ok &= expect_error(SCFT, params, "SCFT without optimizer")
    # SCFT numeric options with which the iteration cannot converge
    for change, what in ((lambda p: p.update(tolerance=float("nan")), "NaN tolerance"),
                         (lambda p: p.update(tolerance=0.0), "zero tolerance"),
                         (lambda p: p.update(stress_scale=float("nan")), "NaN stress_scale"),
                         (lambda p: p["optimizer"].update(mix_min=float("nan")), "NaN optimizer.mix_min"),
                         (lambda p: p["optimizer"].update(max_hist=2.5), "non-integer optimizer.max_hist"),
                         (lambda p: p["optimizer"].update(name="adam"), "unknown optimizer")):
        params = scft_parameters(); change(params)
        ok &= expect_error(SCFT, params, what)
    # L-FTS and CL-FTS take no q_init: grafted chains are rejected at construction
    for cls in (LFTS, CLFTS):
        params = lfts_params() if cls is LFTS else clfts_params()
        params["polymers"][0]["initial_conditions"] = {0: "G"}
        try:
            build(cls, params)
            print(f"FAILED: {cls.__name__} accepted a grafted chain")
            ok = False
        except ValidationError as exc:
            if "free chains" not in str(exc):
                print(f"FAILED: {cls.__name__} rejected a grafted chain with another error: {exc}")
                ok = False
    return ok


def check_solver_options():
    """Solver options: defaults and explicit values reach the propagator solver."""
    ok = True
    calc = build(SCFT, scft_parameters())
    if not (calc.prop_solver.bc == ["periodic"] * 6 and calc.prop_solver.angles is None
            and calc.prop_solver.reduce_memory is False
            and calc.prop_solver.aggregate_propagator_computation is True
            and calc.smearing.enabled is False):
        print("FAILED: SCFT solver defaults")
        ok = False
    params = scft_parameters()
    params.update({"bc": ["reflecting"] * 6, "reduce_memory": True, "aggregate_propagator_computation": False})
    calc = build(SCFT, params)
    if not (calc.prop_solver.bc == ["reflecting"] * 6 and calc.prop_solver.reduce_memory is True
            and calc.prop_solver.aggregate_propagator_computation is False):
        print("FAILED: SCFT solver options (bc, reduce_memory, aggregation)")
        ok = False
    params = scft_parameters(); params["angles"] = [90.0, 90.0, 90.0]
    if build(SCFT, params).prop_solver.angles != [90.0, 90.0, 90.0]:
        print("FAILED: SCFT angles")
        ok = False
    params = scft_parameters(); params["space_group"] = {"symbol": "Im-3m"}
    calc = build(SCFT, params)
    if not (calc.sg is not None and calc.cell.crystal_system == "Cubic" and calc.cell.lx_reduced_indices == [0]):
        print("FAILED: SCFT space group")
        ok = False
    return ok


def check_space_group_input():
    """hall_number None means no Hall number (the symbol alone); malformed space_group inputs raise
    ValidationError."""
    ok = True
    params = scft_parameters(); params["space_group"] = {"symbol": "Im-3m", "hall_number": None}
    if build(SCFT, params).sg.get_hall_number() != 529:
        print("FAILED: space_group with hall_number None")
        ok = False

    # malformed space_group inputs raise ValidationError
    for group, what in (({"hall_number": 529}, "space_group without a symbol"), ("Im-3m", "space_group as a string"),
                        ({"symbol": "Im-3m", "hall_number": 529.0}, "a float hall_number"),
                        ({"symbol": "Im-3m", "hall_number": True}, "a boolean hall_number"),
                        ({"symbol": "Im-3m", "hall_number": 531}, "hall_number 531")):
        params = scft_parameters(); params["space_group"] = group
        ok &= expect_error(SCFT, params, what)
    return ok


def check_unusable_scft_input():
    """SCFT input that the run cannot use is refused before any solver is built: the smearing with a
    space group, box relaxation with cn-adi2 (no stress), and the options that validate_scft_params
    refuses; the same options that the run can use pass."""
    ok = True
    # the smearing works on full-grid fields: the input validation refuses it with a space group,
    # before any solver is built
    params = scft_parameters(); params["space_group"] = {"symbol": "Im-3m"}
    params["smearing"] = {"type": "gaussian", "a_int": 0.1}
    try:
        validate_scft_params(params)
        print("FAILED: smearing with a space group passed the input validation")
        ok = False
    except ValidationError as error:
        if "not available with 'space_group'" not in str(error):
            print("FAILED: smearing with a space group:", error)
            ok = False

    # box relaxation needs the stress, which the real-space method does not compute
    params = scft_parameters(); params.update(numerical_method="cn-adi2", relax_cell=True)
    ok &= expect_error(SCFT, params, "relax_cell with cn-adi2")

    # SCFT input that the run cannot use is refused by validate_scft_params, before any solver is built
    electrostatics = {"charges": {"A": 1.0, "B": -1.0}, "coupling": 1.0}
    for change, what, message in (
            (lambda p: p.update(max_iter=10.5), "max_iter 10.5", "'max_iter' must be an integer"),
            (lambda p: p.update(max_iter="5"), "max_iter '5'", "'max_iter' must be an integer"),
            (lambda p: p.update(max_iter=0), "max_iter 0", "'max_iter' must be an integer"),
            (lambda p: p.update(nx=[8, 8], lx=[4.0, 4.0], crystal_system="Cubic"), "Cubic for a 2D box",
             "'crystal_system' 'Cubic' is not valid for a 2D box"),
            (lambda p: p.update(crystal_system="Cubik"), "an unknown crystal system", "'crystal_system' 'Cubik'"),
            (lambda p: p.update(numerical_method="cn-adi2", relax_cell=True), "relax_cell with cn-adi2",
             "'cn-adi2' computes none"),
            (lambda p: p.update(relax_cell=True, bc=["reflecting"] * 6, smearing={"type": "gaussian", "a_int": 0.1},
                                electrostatics=electrostatics), "relax_cell with electrostatics and walls",
             "needs a periodic box")):
        params = scft_parameters(); change(params)
        try:
            validate_scft_params(params)
            print(f"FAILED: validate_scft_params accepted {what}")
            ok = False
        except ValidationError as error:
            if message not in str(error):
                print(f"FAILED: the ValidationError of {what} does not name {message!r}: {error}")
                ok = False
    # ... while the same options that the run can use pass
    for change in (lambda p: p.update(max_iter=np.int64(5)), lambda p: p.update(crystal_system="Cubic", relax_cell=True),
                   lambda p: p.update(numerical_method="cn-adi2"),
                   lambda p: p.update(relax_cell=True, smearing={"type": "gaussian", "a_int": 0.1},
                                      electrostatics=electrostatics)):
        params = scft_parameters(); change(params)
        validate_scft_params(params)
    return ok


def check_space_group_cell():
    """The cell must match the crystal system of the space group."""
    ok = True
    params = scft_parameters(); params["space_group"] = {"symbol": "Im-3m"}; params["lx"] = [4.0, 4.0, 3.0]
    ok &= expect_error(SCFT, params, "cubic space group with unequal box lengths")
    params = scft_parameters(); params["space_group"] = {"symbol": "Im-3m"}; params["angles"] = [90.0, 90.0, 120.0]
    ok &= expect_error(SCFT, params, "cubic space group with a 120-degree angle")
    params = scft_parameters(); params["space_group"] = {"symbol": "P6_3/mmc", "hall_number": 488}
    ok &= expect_error(SCFT, params, "hexagonal space group without a 120-degree angle")
    params = scft_parameters(); params["space_group"] = {"symbol": "P6_3/mmc", "hall_number": 488}
    params["angles"] = [90.0, 90.0, 120.0]
    if build(SCFT, params).cell.crystal_system != "Hexagonal":
        print("FAILED: SCFT hexagonal space group with a hexagonal cell")
        ok = False
    params = scft_parameters(); params["space_group"] = {"symbol": "P6_3/mmc", "hall_number": 488}; params["angles"] = [120.0]
    ok &= expect_error(SCFT, params, "3D box with a single angle")
    # trigonal groups: the axes setting of the group decides which cell is valid
    params = scft_parameters(); params["space_group"] = {"symbol": "P-3m1"}
    ok &= expect_error(SCFT, params, "hexagonal-axes trigonal group on a cube")
    params = scft_parameters(); params["space_group"] = {"symbol": "P-3m1"}; params["angles"] = [90.0, 90.0, 120.0]
    if build(SCFT, params).cell.crystal_system != "Trigonal":
        print("FAILED: SCFT hexagonal-axes trigonal group with a hexagonal cell")
        ok = False
    params = scft_parameters(); params["space_group"] = {"symbol": "R-3m", "hall_number": 459}; params["angles"] = [90.0, 90.0, 120.0]
    ok &= expect_error(SCFT, params, "rhombohedral-axes group on a hexagonal cell")
    params = scft_parameters(); params["space_group"] = {"symbol": "R-3m", "hall_number": 459}; params["angles"] = [80.0, 80.0, 80.0]
    if build(SCFT, params).cell.crystal_system != "Trigonal":
        print("FAILED: SCFT rhombohedral-axes group on a rhombohedral cell")
        ok = False
    params = scft_parameters(); params["space_group"] = {"symbol": "R-3m", "hall_number": 459}; params["angles"] = [80.0, 80.0, 80.0]
    params["relax_cell"] = True
    ok &= expect_error(SCFT, params, "box relaxation with a rhombohedral-axes setting")
    return ok


def check_dictionary_not_shared():
    """Changing the user's dictionary after construction does not affect the object."""
    ok = True
    params = scft_parameters()
    calc = build(SCFT, params)
    params["max_iter"] = 1
    params["chi_n"]["A,B"] = 0.0
    params["polymers"][0]["volume_fraction"] = 0.2
    if not (calc.max_iter == 2000 and calc.chi_n == {"A,B": 15.0}
            and calc.polymers[0]["volume_fraction"] == 1.0):
        print("FAILED: SCFT shares the user's dictionary")
        ok = False
    return ok


def check_auto_platform():
    """platform "auto" is accepted."""
    ok = True
    params = scft_parameters(); params["platform"] = "auto"
    if build(SCFT, params).prop_solver.platform not in PlatformSelector.avail_platforms():
        print("FAILED: platform auto")
        ok = False
    return ok


def check_chi_n_matrix():
    """SCFT accepts a singular chi N matrix (a missing pair) and rejects a single monomer type in the
    incompressible model."""
    ok = True
    params = scft_parameters()
    params["segment_lengths"] = {"A": 1.0, "B": 1.0, "C": 1.0}
    params["chi_n"] = {"A,B": 15.0, "A,C": 5.0}
    try:
        build(SCFT, params)
    except ValidationError as e:
        print(f"FAILED: SCFT with a singular chi matrix (missing B,C pair) raised: {e}")
        ok = False
    params = scft_parameters()
    params["segment_lengths"] = {"A": 1.0}
    params["chi_n"] = {}
    params["polymers"] = [{"volume_fraction": 1.0, "blocks": [{"type": "A", "length": 1.0}]}]
    ok &= expect_error(SCFT, params, "SCFT with a single monomer type")
    return ok


def check_mean_concentrations():
    """Mean concentrations from the chain compositions (random copolymer, alpha != 1)."""
    ok = True
    params = scft_parameters()
    params["polymers"] = [
        {"volume_fraction": 0.3, "blocks": [{"type": "A", "length": 0.7}]},
        {"volume_fraction": 0.7, "blocks": [{"type": "R", "length": 1.0, "monomer_fractions": {"A": 0.5, "B": 0.5}}]},
    ]
    calc = build(SCFT, params)
    if not np.allclose(calc.mean_concentrations(), [0.3 + 0.35, 0.35]):
        print("FAILED: mean concentrations", calc.mean_concentrations())
        ok = False
    return ok


def check_axis_ordering():
    """axis_ordering names each axis of nx once."""
    ok = True
    for ordering in (["a", "a", "c"], ["a", "b"], ["a", "b", "c", "d"], "abc", ["a", "b", 3]):
        params = scft_parameters(); params["axis_ordering"] = ordering
        ok &= expect_error(SCFT, params, f"axis_ordering {ordering!r}", "'axis_ordering' must name each of the axes")
    return ok


def check_crystal_systems():
    """Crystal systems are checked against the dimension and the cell."""
    ok = True
    # crystal systems are checked against the dimension
    params = scft_parameters(); params["nx"] = [8, 8]; params["lx"] = [4.0, 4.0]; params["crystal_system"] = "Cubic"
    ok &= expect_error(SCFT, params, "Cubic for a 2D box", "not valid for a 2D box")
    # ... and against the cell, which relaxation keeps but does not set (without a space group)
    for lx, angles, system in (([4.0, 4.0, 6.0], None, "Hexagonal"), ([4.0, 5.0, 6.0], None, "Cubic"),
                               ([4.0, 5.0, 6.0], None, "Tetragonal"), ([4.0, 4.0, 4.0], [90.0, 90.0, 100.0], "Orthorhombic"),
                               ([4.0, 4.0, 6.0], [90.0, 100.0, 120.0], "Hexagonal"),
                               ([4.0, 4.0, 4.0], [80.0, 100.0, 90.0], "Monoclinic"),
                               ([4.0, 5.0], [120.0], None), ([4.0, 4.0], None, "Hexagonal2D")):
        params = scft_parameters(); params.update(nx=[8] * len(lx), lx=lx, relax_cell=True)
        if angles is not None:
            params["angles"] = angles
        if system is not None:
            params["crystal_system"] = system
        try:
            build(SCFT, params)
            print(f"FAILED: crystal system {system} accepted for lx {lx}, angles {angles}")
            ok = False
        except ValidationError:
            pass
    for lx, angles, system in (([4.0, 4.0, 6.0], [90.0, 90.0, 120.0], "Hexagonal"), ([4.0, 4.0, 6.0], None, "Tetragonal"),
                               ([4.0, 5.0, 6.0], [90.0, 100.0, 90.0], "Monoclinic"),
                               ([4.0, 5.0, 6.0], [80.0, 100.0, 70.0], "Triclinic")):
        params = scft_parameters(); params.update(nx=[8, 8, 8], lx=lx, relax_cell=True, crystal_system=system)
        if angles is not None:
            params["angles"] = angles
        if build(SCFT, params).cell.crystal_system != system:
            print(f"FAILED: crystal system {system} for lx {lx}, angles {angles}")
            ok = False
    # A fixed cell is not checked: the crystal system only matters for relaxation
    for lx, angles, system in (([4.0, 5.0], [120.0], None), ([4.0, 5.0, 6.0], None, "Cubic"),
                               ([3.0, 4.0], [60.0], "Orthorhombic")):
        params = scft_parameters(); params.update(nx=[8] * len(lx), lx=lx, relax_cell=False)
        if angles is not None:
            params["angles"] = angles
        if system is not None:
            params["crystal_system"] = system
        build(SCFT, params)
    params = scft_parameters(); params["nx"] = [8, 8]; params["lx"] = [4.0, 4.0]; params["angles"] = [90.0, 90.0, 120.0]
    params["relax_cell"] = True
    calc = build(SCFT, params)
    if not (calc.cell.crystal_system == "Hexagonal2D" and calc.cell.lx_reduced_indices == [0]):
        print("FAILED: Hexagonal2D classification", calc.cell.crystal_system, calc.cell.lx_reduced_indices)
        ok = False
    # The angles a crystal system fixes, and the classification of a 2D cell, use the test of the box
    # (1e-10 rad): 1e-8 degrees (1.7e-10 rad) from 90 or 120 is another cell, 1e-9 degrees is not
    for offset, accepted in ((1e-9, True), (1e-8, False)):
        params = scft_parameters(); params.update(lx=[4.0, 4.0, 6.0], angles=[90.0, 90.0 + offset, 90.0],
                                                  relax_cell=True, crystal_system="Tetragonal")
        try:
            build(SCFT, params)
            passed = True
        except ValidationError:
            passed = False
        params = scft_parameters(); params.update(nx=[8, 8], lx=[4.0, 4.0], angles=[120.0 + offset], relax_cell=True)
        system = build(SCFT, params).cell.crystal_system
        if passed != accepted or system != ("Hexagonal2D" if accepted else "Oblique2D"):
            print(f"FAILED: an angle {offset} degrees off: Tetragonal accepted {passed}, 2D classified {system}")
            ok = False
    return ok


def check_required_keys():
    """L-FTS without compressor, recording or verbose_level, SCFT without relax_cell and CL-FTS without
    langevin are refused."""
    ok = True
    for key in ("compressor", "recording", "verbose_level"):
        params = lfts_params(); del params[key]
        ok &= expect_error(LFTS, params, f"LFTS without {key}")
    params = scft_parameters(); del params["relax_cell"]
    ok &= expect_error(SCFT, params, "SCFT without relax_cell")
    params = clfts_params(); del params["langevin"]
    ok &= expect_error(CLFTS, params, "CLFTS without langevin")
    return ok


def check_options_of_other_methods():
    """Each method ignores the options of the other methods with a warning that names them, so that one
    input serves SCFT and the Langevin methods: the saddle and compressor of L-FTS in CL-FTS, the CL-FTS
    option dynamic_stabilization (also by its alias) in L-FTS, the space group and the other options of
    SCFT in L-FTS and CL-FTS, and the Langevin options in SCFT; a key that no method reads is refused."""
    ok = True
    for key in ("saddle", "compressor"):
        params = clfts_params(); params[key] = lfts_params()[key]
        ok &= expect_ignored(CLFTS, params, f"CLFTS with the L-FTS option '{key}'", key)
    for key in ("dynamic_stabilization", "alpha_ds"):
        params = lfts_params(); params[key] = 0.05
        ok &= expect_ignored(LFTS, params, f"LFTS with the CL-FTS option '{key}'", "dynamic_stabilization")
    scft_options = {"relax_cell": True, "crystal_system": "Cubic", "optimizer": scft_parameters()["optimizer"],
                    "stress_scale": 0.5, "max_iter": 10, "tolerance": 1e-6,
                    "space_group": {"symbol": "Im-3m"}}
    for cls, params in ((LFTS, lfts_params()), (CLFTS, clfts_params())):
        for key, value in scft_options.items():
            ok &= expect_ignored(cls, {**params, key: value}, f"{cls.__name__} with the SCFT option '{key}'",
                                 f"{key} (SCFT")
    for key, value in lfts_params().items():
        if key not in scft_parameters():
            ok &= expect_ignored(SCFT, {**scft_parameters(), key: value}, f"SCFT with the Langevin option '{key}'",
                                 key)
    for cls, params in ((SCFT, scft_parameters()), (LFTS, lfts_params()), (CLFTS, clfts_params())):
        ok &= expect_error(cls, {**params, "relax_cel": False}, f"{cls.__name__} with a misspelled key",
                           "does not take a 'relax_cel' parameter: did you mean 'relax_cell'?")
    return ok


def check_section_keys():
    """So is a key that a section of the method does not take, which would leave its option at the default
    (the deep-langevin-fts names l and dT of WTMD among them); the sections of another method are ignored
    with what they hold."""
    ok = True
    sections = {"langevin": lfts_params()["langevin"], "recording": lfts_params()["recording"],
                "saddle": lfts_params()["saddle"], "compressor": lfts_params()["compressor"], "wtmd": {"ell": 4},
                "smearing": {"type": "gaussian", "a_int": 0.1}, "optimizer": scft_parameters()["optimizer"],
                "space_group": {"symbol": "Im-3m"}}
    for cls, params, names in ((SCFT, scft_parameters(), ("optimizer", "space_group", "smearing")),
                               (LFTS, lfts_params(), ("langevin", "recording", "saddle", "compressor", "wtmd",
                                                      "smearing")),
                               (CLFTS, clfts_params(), ("langevin", "recording", "smearing"))):
        for section in names:
            ok &= expect_error(cls, {**params, section: {**sections[section], "unknown_key": 1}},
                               f"{cls.__name__} with an unknown key in '{section}'",
                               f"'{section}' has unknown keys: ['unknown_key']")
    for cls, params, section, key, message in (
            (LFTS, lfts_params(), "langevin", "integrater", "(did you mean 'integrator'?); it takes dt, integrator, "
                                                            "max_step, nbar"),
            (CLFTS, clfts_params(), "recording", "pressur", "did you mean 'pressure'?"),
            (LFTS, lfts_params(), "saddle", "max_retry", "did you mean 'max_retries'?"),
            (SCFT, scft_parameters(), "optimizer", "max_hst", "did you mean 'max_hist'?"),
            (LFTS, lfts_params(), "wtmd", "l", "'wtmd' has unknown keys: ['l']"),
            (LFTS, lfts_params(), "wtmd", "dT", "'wtmd' has unknown keys: ['dT']")):
        ok &= expect_error(cls, {**params, section: {**sections[section], key: 2}},
                           f"{cls.__name__} with '{section}.{key}'", message)
    ok &= expect_ignored(CLFTS, {**clfts_params(), "saddle": {"unknown_key": 1}},
                         "CLFTS with an unknown key in the L-FTS section 'saddle'", "saddle (L-FTS")
    return ok


def check_polymer_and_ion_keys():
    """And a key that a polymer or a block does not take: a misspelled multiplicity would build one arm,
    a misspelled initial_conditions a free chain; and a key that a point ion of electrostatics does not
    take."""
    ok = True
    for cls, params in ((SCFT, scft_parameters()), (LFTS, lfts_params()), (CLFTS, clfts_params())):
        given = copy.deepcopy(params); given["polymers"][0]["initial_condition"] = {0: "G"}
        ok &= expect_error(cls, given, f"{cls.__name__} with 'polymers[0].initial_condition'",
                           "'polymers[0]' has unknown keys: ['initial_condition'] (did you mean 'initial_conditions'?); "
                           "it takes blocks, chemical_potential, initial_conditions, volume_fraction")
        given = copy.deepcopy(params); given["polymers"][0]["blocks"][1]["multiplicty"] = 3
        ok &= expect_error(cls, given, f"{cls.__name__} with 'polymers[0].blocks[1].multiplicty'",
                           "'polymers[0].blocks[1]' has unknown keys: ['multiplicty'] (did you mean 'multiplicity'?); "
                           "it takes length, monomer_fractions, multiplicity, type, u, v")
    # So is a key that a point ion of electrostatics does not take (TestGibbsEnsemble checks the boxes of
    # the Gibbs ensemble)
    ions = {"Na": {"valence": 1.0, "concentration": 0.0, "smearing_length": 0.1, "valance": 1.0}}
    for cls, params in ((SCFT, scft_parameters()), (CLFTS, clfts_params())):
        given = {**params, "smearing": {"type": "gaussian", "a_int": 0.1},
                 "electrostatics": {"charges": {"A": 0.0}, "coupling": 10.0, "n_segments": 50, "ions": ions}}
        ok &= expect_error(cls, given, f"{cls.__name__} with 'electrostatics.ions.Na.valance'",
                           "'electrostatics.ions.Na' has unknown keys: ['valance'] (did you mean 'valence'?); "
                           "it takes chemical_potential, concentration, smearing_length, valence")
    return ok


def check_langevin_option_values():
    """The values of the L-FTS and CL-FTS options: the alpha_ds default, verbose_level, the compressor,
    WTMD (a 2D grid, in CL-FTS, the bin width, chi N) and dynamic_stabilization with its alias."""
    ok = True
    if build(CLFTS, clfts_params()).alpha_ds != 0.0:
        print("FAILED: CLFTS alpha_ds default")
        ok = False
    for level in (0, 1, 2):
        params = lfts_params(); params["verbose_level"] = level
        if not (build(LFTS, params).verbose_level == level
                and build(CLFTS, clfts_params(params)).verbose_level == level):
            print(f"FAILED: verbose_level {level}")
            ok = False
    params = lfts_params(); params["verbose_level"] = 3
    ok &= expect_error(LFTS, params, "LFTS verbose_level 3")
    ok &= expect_error(CLFTS, clfts_params(params), "CLFTS verbose_level 3")
    params = lfts_params(); params["compressor"]["name"] = "foo"
    ok &= expect_error(LFTS, params, "LFTS unknown compressor")
    params = lfts_params(); params["wtmd"] = {"ell": 4}; params["nx"] = [8, 8]; params["lx"] = [4.0, 4.0]
    ok &= expect_error(LFTS, params, "WTMD on a 2D grid")
    params = clfts_params(); params["wtmd"] = {"ell": 4}
    ok &= expect_ignored(CLFTS, params, "CL-FTS with a wtmd block", "wtmd (L-FTS)")
    # A bin width that does not divide the range is refused by the constructor
    params = lfts_params(); params["wtmd"] = {"psi_min": 0.0, "psi_max": 1.0, "dpsi": 0.3}
    try:
        build(LFTS, params)
        print("FAILED: WTMD bin width that does not divide the range did not raise ValidationError")
        ok = False
    except ValidationError as error:
        if "dpsi" not in str(error):
            print(f"FAILED: the refusal of a WTMD bin width does not name dpsi: {error}")
            ok = False
    for chi_n in (0.0, -5.0):   # no real auxiliary (exchange) field for the order parameter
        params = lfts_params(); params["wtmd"] = {"ell": 4}; params["chi_n"] = {"A,B": chi_n}
        ok &= expect_error(LFTS, params, f"WTMD at chi_n {chi_n}")
    params = clfts_params(); params.update(dynamic_stabilization=0.0, alpha_ds=0.02)
    ok &= expect_error(CLFTS, params, "dynamic_stabilization together with its alias alpha_ds")
    return ok


def check_retired_options():
    """The retired stress_interval and fts_consistent_energy: every method ignores them, whatever their
    value, with one warning."""
    ok = True
    for cls, params in ((SCFT, scft_parameters()), (LFTS, lfts_params()), (CLFTS, clfts_params())):
        for key in ("stress_interval", "fts_consistent_energy"):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                build(cls, {**params, key: "fast"})
            if [str(w.message).split(":")[0] for w in caught] != [f"'{key}' is ignored"]:
                print(f"FAILED: {cls.__name__} with {key} warned {[str(w.message) for w in caught]}")
                ok = False
    return ok


def main():
    """Runs every topic in turn; a topic that stops at an assert names itself in the traceback, the
    others in the last line."""
    topics = [check_chi_n_pairs, check_angles, check_nan_mass_error, check_verbose_level_zero,
              check_discrete_method, check_absent_composition_mode, check_scft_options, check_chi_n_completion,
              check_random_copolymer, check_input_unchanged, check_langevin_options, check_invalid_input,
              check_solver_options, check_space_group_input, check_unusable_scft_input, check_space_group_cell,
              check_dictionary_not_shared, check_auto_platform, check_chi_n_matrix, check_mean_concentrations,
              check_axis_ordering, check_crystal_systems, check_required_keys, check_options_of_other_methods,
              check_section_keys, check_polymer_and_ion_keys, check_langevin_option_values, check_retired_options,
              check_none_keys, check_ignored_keys]
    failed = [topic.__name__ for topic in topics if not topic()]
    if failed:
        print(f"Test failed, parameter handling: {', '.join(failed)}")
        return 1
    print("Test passed, parameter handling")
    return 0


if __name__ == "__main__":
    # The L-FTS and CL-FTS runs record into the relative directory "data"; keep it out of the
    # directory the test is started from
    previous = os.getcwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            status = main()
        finally:
            os.chdir(previous)   # Windows cannot remove the current directory
    sys.exit(status)
