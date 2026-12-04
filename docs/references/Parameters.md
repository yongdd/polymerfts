# Parameter Reference

This document provides a complete reference for all simulation parameters.

`SCFT`, `LFTS` and `CLFTS` read the keys of their own sections and the shared ones (system, chains,
numerical method, platform, memory, smearing; `electrostatics` in SCFT and CL-FTS). One input can serve all
three at its top level: a method ignores the options of the others, such as `relax_cell` in L-FTS or
`langevin` in SCFT, with one warning that lists them (a section of another method is ignored with its
content). Two keys would change the system rather than add an option, and raise
`ValidationError`: `electrostatics` in L-FTS, which has no electrostatic potential and would simulate a
neutral system, and `axis_ordering` in L-FTS and CL-FTS, which would read the shared `nx`, `lx`, `bc` and
`angles` in another order than SCFT ([Axis Ordering](#axis-ordering)). A top-level key that no method
reads, such as a misspelled key, raises `ValidationError` naming the key and the closest valid one. So
does a key that a section the method reads does not take (in `langevin`, `recording`, `saddle`,
`compressor`, `wtmd`, `optimizer`, `space_group`, `smearing`, `electrostatics` and `gibbs_ensemble`), or
that an entry of `polymers` or of its `blocks` does not take: its error also lists the keys of the section
or entry, which the tables below give.

A top-level key given the value `None` (`null` or `~` in YAML) is the same as an absent key: the method
uses its default, or reports a required key as missing. A keyword override of `from_file` given as `None`
removes the key of the file, so the method uses its default too. Inside a section `None` has the meaning
that its option documents, such as `"counterion": None` of `electrostatics`.

## Table of Contents

1. [Simulation Setup](#simulation-setup)
2. [Chain Definition](#chain-definition)
3. [Numerical Methods](#numerical-methods)
4. [Platform](#platform)
5. [SCFT Parameters](#scft-parameters)
6. [L-FTS Parameters](#l-fts-parameters)
7. [CL-FTS Parameters](#cl-fts-parameters) (with the [Gibbs ensemble](#gibbs-ensemble))
8. [Advanced Options](#advanced-options)
9. [Example Configurations](#example-configurations)

---

## Simulation Setup

### Grid Parameters

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `nx` | list[int] | Grid points per dimension | `[32, 32, 32]` |
| `lx` | list[float] | Box lengths (in units of $`b N_{ref}^{1/2}`$) | `[4.0, 4.0, 4.0]` |

### Boundary Conditions

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `bc` | list[str] | Boundary conditions, low and high side of each direction (6 values for 3D) | `["periodic"] * (2 * dim)` |

**Boundary condition types:**
- `"periodic"`: Cyclic boundary (uses FFT)
- `"reflecting"`: Zero flux / Neumann (uses DCT)
- `"absorbing"`: Zero value / Dirichlet (uses DST)

Boundary condition names are case-insensitive, including with pressure recording and Gibbs ensembles.

Note: FFT/DCT/DST apply to the pseudo-spectral methods (RQM4, RK2, PS). The real-space methods CN-ADI2 and RS implement these boundary conditions with ghost cells.

**Restrictions:**
- Pseudo-spectral methods (RQM4, RK2 and PS) require every direction to be periodic or every direction to be non-periodic; each non-periodic direction may be reflecting or absorbing independently of the others (e.g. reflecting in x and z, absorbing in y). Mixing periodic with non-periodic directions raises an error on all platforms.
- Mixing periodic and non-periodic directions (e.g., periodic in x/y, reflecting in z) requires a real-space method: `"numerical_method": "cn-adi2"` for continuous chains or `"rs"` for discrete chains. These also take a different wall at each end of an axis (e.g., absorbing at z = 0 and reflecting at z = L).
- Stress computation (and therefore `relax_cell`) supports periodic, reflecting, and absorbing boundary conditions (real fields; every method except `"cn-adi2"`).
- Reflecting or absorbing walls need an orthogonal cell (all angles 90°), and a `space_group` needs periodic boundaries in every direction; both combinations are rejected.
- Impenetrable regions (a `mask`) are available through `PropagatorSolver(mask=...)` only; `SCFT`, `LFTS` and `CLFTS` reject a `mask` parameter.

**Example (reflecting in z, periodic in x/y — requires `"numerical_method": "cn-adi2"` or `"rs"`):**
```python
"bc": ["periodic", "periodic",      # x: low, high
       "periodic", "periodic",      # y: low, high
       "reflecting", "reflecting"]  # z: low, high
```

---

## Chain Definition

### Basic Chain Parameters

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `chain_model` | str | `"continuous"` or `"discrete"` | `"continuous"` |
| `ds` | float | Contour step size (typically $`1/N_{ref}`$) | `0.01` |

### Monomer Properties

| Parameter | Type | Description | Example |
|-----------|------|-------------|---------|
| `segment_lengths` | dict | Relative statistical segment lengths $`b/b_{ref}`$ (linear ratio; the code squares this internally). The keys are the monomer names: non-empty strings without `,`, which separates the two names of a `chi_n` pair | `{"A": 1.0, "B": 1.0}` |
| `chi_n` | dict | Flory-Huggins parameters × $`N_{ref}`$; pairs that are omitted do not interact (χN = 0). A singular χN matrix (e.g. a zero pair in a three-monomer system, or chemically identical monomers) is accepted. Incompressible SCFT rejects a single monomer type | `{"A,B": 20.0}` |
| `zeta_n` | float | (Optional) Compressibility parameter $`\zeta N \geq 0`$ of the compressible model. Omitted: incompressible ($`\sum_i \phi_i = 1`$) in SCFT and L-FTS; CL-FTS needs a finite value and defaults to `100.0` | `100.0` |

### Polymer Definition

| Parameter | Type | Description |
|-----------|------|-------------|
| `polymers` | list[dict] | List of polymer species |

**Each polymer dictionary:**

| Key | Type | Description |
|-----|------|-------------|
| `volume_fraction` | float | Volume fraction in system |
| `chemical_potential` | float | (CL-FTS) In place of `volume_fraction`: a grand-canonical species with the chemical potential $`\beta\mu_p`$ per chain, in the convention $`\beta\mu_p = \ln(\phi_p/\alpha_p) - \ln Q_p`$ of the recorded chemical potentials; the number of chains per reference chain is $`e^{\beta\mu_p} Q_p`$. $`\vert\beta\mu_p\vert`$ may not exceed 700, so that the fugacity $`e^{\beta\mu_p}`$ is a normal double (it overflows above 709.78). Not for grafted chains or random copolymers |
| `blocks` | list | Block specifications |
| `initial_conditions` | dict | (Optional) Custom propagator initial conditions per node, e.g. `{0: "G"}` maps node 0 to the initial condition labeled `"G"` in `q_init` (used for grafted chains). Labels may contain letters, digits and underscores only. Only SCFT takes `q_init`: L-FTS and CL-FTS reject grafted chains |

`SCFT.run(..., q_init={"G": profile})` accepts real, finite full-grid graft profiles in the input axis order. With a space group, a full profile must have the group's symmetry and is converted to the solver's active reduced basis; an incompatible profile raises `ValidationError` rather than changing the graft distribution. Profiles with `prop_solver.n_grid` values in that reduced basis are also accepted and already use standard axes, regardless of `axis_ordering`. They must have the full space group's symmetry too: a physical reduced basis can represent profiles with less symmetry than the selected group. If the full and reduced sizes coincide, the full-grid axis convention applies.

**Block format:** Each block is a dictionary with:
- `"type"`: Monomer type (string)
- `"length"`: Contour length (float)
- `"v"`: Start vertex (optional for linear chains)
- `"u"`: End vertex (optional for linear chains)
- `"monomer_fractions"`: (Optional) Random copolymer, see below
- `"multiplicity"`: (Optional) Number of copies $`1 \le m \le 10^6`$ of the block and of everything on its `u` side, attached at `v` (default 1); a real number continues an integer number of identical arms, see below

Discrete block lengths must be integer multiples of `ds`. Lengths within the absolute
acceptance tolerance of `1e-9` are snapped to the selected multiple. Composition means,
electroneutrality checks, counterion concentrations, thermodynamic corrections and Gibbs
ensemble amounts all use these same native block lengths. The original input lengths
remain in the saved parameters.

```python
"polymers": [{
    "volume_fraction": 1.0,
    "blocks": [
        {"type": "A", "length": 0.5},  # A block, 50% of chain
        {"type": "B", "length": 0.5}   # B block, 50% of chain
    ]
}]
```

The volume fractions sum to 1. With grand-canonical polymers (`chemical_potential`) those of the canonical polymers sum to at most 1, and the grand-canonical chains fill the rest on average ([model](../theory/PolymerFieldTheory.md#6-grand-canonical-species)).

**Random copolymer:** a polymer with a single block that has a `"monomer_fractions"` dictionary, e.g. `{"type": "R", "length": 1.0, "monomer_fractions": {"A": 0.5, "B": 0.5}}`, is a random copolymer of the listed monomer types. `"type"` is a new name that is not in `segment_lengths`, the fractions must sum to 1 within an absolute tolerance of `1e-10` and are used without normalization, and the chain uses the field $`\sum_i f_i w_i`$ and the segment length $`(\sum_i f_i b_i^2)^{1/2}`$; its concentration is split among the monomer types by the fractions (see `examples/blend/lfts/MixtureBlockRandom.py`).

**Block multiplicity:** a block with `"multiplicity": m` stands for `m` copies of itself and of all blocks on its `u` side, attached at its `v` vertex, so a star with `n` identical arms is one arm with multiplicity `n`. `m` may be any real number from 1 to 10⁶: the junction at `v` takes the propagator of that branch to the power `m` (`m - 1` for the propagator that enters one of the copies), and the copies count `m` times in the concentrations and in the chain length $`\alpha`$ ([theory](../theory/ChainPropagators.md#43-real-number-of-arms-block-multiplicity)). Two blocks with multiplicities must not lie each on the `u` side of the other, and `v` must not be a grafted chain end. SCFT and L-FTS take real multiplicities; CL-FTS (complex fields) takes integers only. A real power needs positive propagators: where a numerical propagator turns negative (Crank-Nicolson next to absorbing walls, a pseudo-spectral method in a strong field), the computation stops with an error. A polymer with multiplicities is computed without propagator aggregation, and `get_block_concentration` gives the concentration of all copies of a block.

### Polymer Architectures

**Linear AB diblock:**
```python
"blocks": [
    {"type": "A", "length": 0.5},
    {"type": "B", "length": 0.5}
]
#   0 --A-- 1 --B-- 2
```

**Star polymer (3-arm AB):**
```python
"blocks": [
    {"type": "A", "length": 0.5, "v": 0, "u": 1},
    {"type": "A", "length": 0.5, "v": 0, "u": 2},
    {"type": "A", "length": 0.5, "v": 0, "u": 3},
    {"type": "B", "length": 0.5, "v": 1, "u": 4},
    {"type": "B", "length": 0.5, "v": 2, "u": 5},
    {"type": "B", "length": 0.5, "v": 3, "u": 6}
]
#      4        5        6
#      |B       |B       |B
#      1        2        3
#       \   A   |   A   /
#        \      |      /
#         ------0------
```

**Star with a real number of arms (A<sub>n</sub>B<sub>n</sub>, n = 5.6):**
```python
"blocks": [
    {"type": "A", "length": 0.5, "v": 0, "u": 1, "multiplicity": 5.6},
    {"type": "B", "length": 0.5, "v": 0, "u": 2, "multiplicity": 5.6}
]
#   1 --A-- 0 --B-- 2, each arm 5.6 times
```

**ABC triblock:**
```python
"blocks": [
    {"type": "A", "length": 0.33},
    {"type": "B", "length": 0.34},
    {"type": "C", "length": 0.33}
]
#   0 --A-- 1 --B-- 2 --C-- 3
```

---

## Numerical Methods

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `numerical_method` | str | Algorithm for propagator computation | `"rqm4"` (continuous), `"ps"` (discrete) |

**Available methods:**

| Value | Order | Type | Description |
|-------|-------|------|-------------|
| `"rqm4"` | 4th | Pseudo-spectral | Richardson extrapolation (default) |
| `"rk2"` | 2nd | Pseudo-spectral | Rasmussen-Kalosakas operator splitting |
| `"cn-adi2"` | 2nd | Real-space | Crank-Nicolson ADI (continuous chains) |
| `"ps"` | – | Pseudo-spectral | Bond convolution through FFTs (discrete chains, default) |
| `"rs"` | – | Real-space | The same bond summed on the grid (discrete chains) |

**Restrictions:**
- `"rqm4"`, `"rk2"` and `"cn-adi2"` are for continuous chains, `"ps"` and `"rs"` for discrete chains; a method of the other chain model raises an error.
- The real-space methods `"cn-adi2"` and `"rs"` are the only ones that mix periodic and non-periodic boundary conditions; the pseudo-spectral methods require every direction to be periodic or every direction to be non-periodic (see [Boundary Conditions](#boundary-conditions)). The real-space methods need an orthogonal cell; `"cn-adi2"` computes no stress (no `relax_cell`).
- `"rs"` keeps every concentration positive in fields that change by more than about 30 kT per chain where the chains hardly reach, such as grafted and charged brushes; there the FFT round-off of `"ps"` turns them negative. See [NumericalMethods.md](../theory/NumericalMethods.md#43-rs-real-space-bond-convolution).

See [NumericalMethods.md](../theory/NumericalMethods.md) for benchmarks.

---

## Platform

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `platform` | str | Computational backend | Auto-selected |

**Available platforms:**
- `"auto"`: automatic selection (the default; see below)
- `"cuda"`: NVIDIA GPU (cuFFT)
- `"cpu-mkl"`: CPU (Intel MKL library)
- `"cpu-fftw"`: CPU (FFTW library, GPL license)

**Auto-selection logic** (same for `PropagatorSolver`, `SCFT`, `LFTS` and `CLFTS`):
- 1D simulations → the first CPU backend of the build
- 2D/3D simulations → `"cuda"` if available, else CPU

**Threads.** The number of propagators computed at the same time is `OMP_NUM_THREADS` (CPU threads, or at most 4 CUDA streams). `import polymerfts` sets `OMP_NUM_THREADS=1` and `OMP_STACKSIZE=1G` when they are not set; set other values in the shell or before the import ([Installation](../getting-started/Installation.md#threads)).

---

## SCFT Parameters

`SCFT(params)` reads the shared parameters above plus the keys below. These keys and `space_group` are read by `SCFT` only, except `electrostatics`, which `CLFTS` reads too: `LFTS` and `CLFTS` ignore them with a warning, but refuse `axis_ordering` (and `LFTS` refuses `electrostatics`).

### Optimizer

| Parameter | Type | Description |
|-----------|------|-------------|
| `optimizer` | dict | Anderson mixing configuration (the only optimizer) |

| Key | Type | Description | Typical value |
|-----|------|-------------|---------------|
| `name` | str | Must be `"am"` | `"am"` |
| `max_hist` | int | Maximum history length | `20` |
| `start_error` | float | Error threshold to start Anderson mixing (simple mixing before) | `1e-1` |
| `mix_min` | float | Minimum mixing parameter | `0.1` |
| `mix_init` | float | Initial mixing parameter | `0.1` |

All keys are **required**: omitting one, a name other than `"am"`, a `max_hist` that is not an integer >= 0, or a non-finite or negative `start_error`, `mix_min` or `mix_init` raises `ValidationError`, as do a `tolerance` or `stress_scale` that is not finite and positive. The values above are typical starting points; reduce `mix_min`/`mix_init` to `0.01` if the iteration diverges.

```python
"optimizer": {"name": "am", "max_hist": 20, "start_error": 1e-1, "mix_min": 0.1, "mix_init": 0.1}
```

### Convergence and Box Relaxation

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `max_iter` | int | Maximum number of SCFT iterations (at least 1) | `2000` |
| `tolerance` | float | Stop when the self-consistency error (plus the norm of the stress along the relaxed lattice parameters when the box relaxes) is below this value | `1e-8` |
| `relax_cell` | bool | Relax the box lengths (and, for monoclinic/triclinic/oblique systems, the angles) together with the fields | Required |
| `stress_scale` | float | Scaling of the stress entries in the optimizer vector | `1` |

Box relaxation needs a method with the stress (every method except `"cn-adi2"`) and real fields (see [Box Optimization](#box-optimization) for the restrictions). The stress is computed in every iteration, together with the concentrations. Each iteration changes every box length by at most 10 % and every angle by at most 5°.

### Crystal System

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `crystal_system` | str | Which lattice parameters may vary during box relaxation | `"Orthorhombic"` (see below) |

| Value | Free lengths | Free angles |
|-------|--------------|-------------|
| `"Orthorhombic"` | a, b, c independently | none (all 90°) |
| `"Tetragonal"` | a = b, c | none |
| `"Cubic"` | a = b = c | none |
| `"Hexagonal"` | a = b, c (3D only) | none (γ = 120°) |
| `"Monoclinic"` | a, b, c (3D only) | β |
| `"Triclinic"` | a, b, c (3D only) | α, β, γ |

Without `crystal_system`, a 2D cell with `angles` is classified from γ: 120° → hexagonal (a = b), other non-90° → oblique (a, b and γ free); like the orthogonality test of the box, this and the angles a given `crystal_system` fixes hold to 1e-10 rad. Relaxation never changes the angles that are not free, and its first step overwrites the tied lengths with the first one: with `relax_cell` and without a space group, a given `crystal_system` (and a 2D cell classified as hexagonal) needs `lx` and `angles` that already satisfy the table, for example `"angles": [90, 90, 120]` with a = b for `"Hexagonal"`; otherwise SCFT raises `ValidationError`. A fixed cell (`"relax_cell": false`) is not checked. Tied lengths relax along the sum of their stresses, which is also what the convergence test measures; when the structure lacks the symmetry of the tie and the stresses of the tied lengths do not vanish separately, SCFT prints a warning that names a crystal system with free lengths (Orthorhombic, Triclinic for Hexagonal, Oblique2D for Hexagonal2D). With a `space_group` the crystal system comes from the group, and the angles vary only with a monoclinic group (the angle between the two axes perpendicular to its unique axis: β for the unique axis b, γ for c, α for a) or a triclinic group (all three). The table lives in `CRYSTAL_SYSTEMS` in `utils/validation.py`, next to the check of `crystal_system`; [crystal_systems/](../../examples/block_copolymer/scft/crystal_systems/) has examples of the non-orthogonal systems. Valid values depend on the dimension: 3D accepts Orthorhombic, Tetragonal, Cubic, Hexagonal, Monoclinic and Triclinic; 2D accepts Orthorhombic, Hexagonal2D and Oblique2D; 1D only Orthorhombic. Without a space group, `SCFT` raises `ValidationError` for another value.

### Axis Ordering

`SCFT.run(initial_fields=...)` requires one value per full-grid point for each monomer type, each a number that converts to a finite double (integers too, within the double range). Strings, ragged lists, complex arrays and values that are not finite at double precision raise `ValidationError` before the optimizer is reset or the fields are symmetrized. L-FTS and CL-FTS check their `initial_fields` the same way before a run starts; CL-FTS takes complex values. A computation that fails during a run raises `NumericalError` (a `RuntimeError`, `polymerfts.NumericalError`) rather than `ValidationError`: in `SCFT.run` a residual or error level that is not finite, a failed forward/backward partition consistency check, or a final partition function that is not positive and finite with real fields. Its `fields` attribute holds the monomer fields of the failed iteration on the full grid.

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `axis_ordering` | list[str] | Order in which `nx`, `lx`, `bc` and `angles` are given, each axis once, e.g. `["b", "a", "c"]`; the code converts to the standard `[a, b, c]`. The arrays of `initial_fields` (and full-grid `q_init`) are given in the same order as `nx` and transposed too. Results (fields, concentrations, saved files with their `nx` and `lx`) are in the standard order; to pass them back as initial fields of a run with `axis_ordering`, transpose them to its order | `["a", "b", "c"]` |

`LFTS` and `CLFTS` refuse `axis_ordering` with `ValidationError`: they read `nx`, `lx`, `bc` and `angles` in the order given, so that an input with `axis_ordering` would describe another grid there. An input that SCFT shares with the Langevin methods gives these keys in the standard order.

### Output

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `polymer_figure_dir` | str | Directory into which the constructor draws the chain architectures (`polymer_<id>.png`); without it no figures are written | none |

`space_group` and `smearing` are described under [Advanced Options](#advanced-options).

### Electrostatics (Mean Field)

SCFT accepts `electrostatics` as described under [Electrostatics](#electrostatics) and solves the Poisson equation for the electrostatic potential $`\psi`$ together with the fields ([theory](../theory/SelfConsistentFieldTheory.md#25-charged-systems)). It needs `coupling` ($`E`$; SCFT has no $`\bar N`$ for `bjerrum_length`), takes no `psi_dt_scaling`, one smearing length for all monomer types and no `space_group`; box relaxation needs a periodic box. Point ions may be canonical or grand canonical; grand-canonical polymers are not available. `run(..., initial_psi=...)` takes an initial $`\psi`$, by default the uniform potential of the homogeneous state. The results hold `psi` and `ion_chemical_potentials` (also in `save_results`). [ChargedDiblockLamella.py](../../examples/charged/scft/ChargedDiblockLamella.py) relaxes a charged lamella in salt, and [PolyelectrolyteBrush.py](../../examples/charged/scft/PolyelectrolyteBrush.py) grafts charged chains to a charged wall of a closed box.

---

## L-FTS Parameters

### Langevin Dynamics

| Parameter | Type | Description |
|-----------|------|-------------|
| `langevin` | dict | Langevin dynamics configuration |

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `dt` | float | Langevin time step $`\Delta\tau \cdot N_{ref}`$ | Required |
| `nbar` | float | Invariant polymerization index $`\bar{N}`$ | Required |
| `max_step` | int | Final Langevin step number, including steps restored from a checkpoint | Required |
| `integrator` | str | Built-in Langevin method: `"lm"`, `"euler"` or, in CL-FTS with a periodic box, `"etd"` (Leimkuhler-Matthews steps with the exact linear response of the homogeneous state, [CL-FTS theory](../theory/ComplexLangevinSimulation.md#21-exponential-time-differencing)); an `integrator=` constructor argument takes precedence | `"lm"` |

### Saddle Point

| Parameter | Type | Description |
|-----------|------|-------------|
| `saddle` | dict | Saddle point iteration configuration |

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `max_iter` | int | Maximum iterations for saddle point | Required |
| `tolerance` | float | Convergence tolerance | Required |
| `failure_policy` | str | `"retry"`: continue the saddle solve with the same proposed real fields and noise; `"abort"`: stop on the first failure; `"resample"`: explicitly opt into selecting fresh noise | `"retry"` |
| `max_retries` | int | Additional saddle solves after the first failed attempt | `5` |

The initial saddle must converge before drawing Langevin noise. By default a failed step keeps its proposed real fields and noise and continues from the last imaginary-field iterate with a reset compressor history. After exhausting the retries, `SaddlePointError` is raised. The failed step contributes no measurements. `run()` and `continue_run()` return a status dictionary on success; `sim.run_status` and `recording.dir/run_status.json` identify completion or failure and the last accepted step. `SaddlePointError` is a `NumericalError`, the type of the numerical failures that an L-FTS or CL-FTS run checks: also a non-finite Hamiltonian, force, field, concentration or electrostatic potential, lost material conservation, a failed partition consistency check, and, in L-FTS, a partition function that is not positive and finite at a saddle point whose Hamiltonian is not finite. L-FTS records a `SaddlePointError` as `aborted_saddle_failure`; other errors, and every error of CL-FTS, propagate and are recorded as `failed` with the type and message. The `fields` attribute of the error holds the monomer fields `{type: array}` of the failed state where the check has them (complex in CL-FTS), else `None`.

When no imaginary auxiliary fields remain (for example, the ideal reference limit with `zeta_n=0` and zero interactions), L-FTS evaluates concentrations and energy directly, with zero saddle iterations and error. Checkpointing and recording still run at the requested intervals.

The optional `"resample"` policy draws fresh noise after a failed solve instead. Each redraw emits a warning and increments `noise_resamples`; convergence-dependent selection can alter the sampled distribution. Initial-saddle retries never draw noise, regardless of the policy.

### Recording

NumPy floating-point parameters, including `longdouble`, are converted to Python double precision in portable metadata and result files. Finite extended-precision scalars that would overflow or become zero during conversion are rejected; the input dictionary is not modified.

| Parameter | Type | Description |
|-----------|------|-------------|
| `recording` | dict | Data recording configuration |

| Key | Type | Description |
|-----|------|-------------|
| `dir` | str | Output directory name; a run also draws the chain architectures here (`polymer_<id>.png`) |
| `checkpoint_interval` | int | Interval for saving complete restart checkpoints |
| `sample_interval` | int | Collect H, dH/dχN, drift and structure-function samples every N Langevin steps |
| `statistics_save_interval` | int | Save the collected histories and averaged structure functions, then reset the accumulators, every N Langevin steps |
| `pressure` | bool | (CL-FTS, optional) Also record the osmotic pressure at every sample; needs a periodic box, free chains and a method with the stress (not `cn-adi2`). Default `False` |
| `concentrations` | bool | (CL-FTS, optional) Also record the mean concentration of every monomer type and point ion on the grid, over all steps. Default `False` |

All intervals are positive integer counts of Langevin steps. Structure functions are normalized by the actual sample count, including when `statistics_save_interval` is not a multiple of `sample_interval`. Measurement files include `sample_count` and a JSON string `simulation_metadata_json`. Hamiltonian files also record `drift_max_history`: the maximum absolute scaled force used for each sampled transition, including dynamical stabilization in CL-FTS. CL-FTS also records `drift_max_step_history`, the maximum of every step for each auxiliary field (one column per field), and with electrostatics `psi_drift_max_step_history`. With canonical single-site species (discrete chains of one segment, point ions) it records `partition_ratio_step_history`, the ratio $`\vert Q_s \vert / \langle \vert e^{-u_s} \vert \rangle`$ of every step for each species (columns named by `partition_ratio_species_json`), which approaches zero near a zero of $`Q_s`$. Checkpoints keep the steps since the last statistics file; a run continued from a checkpoint without them (written by release 0.10.0) records the steps from the restart on. See [ComplexLangevinSimulation.md](../theory/ComplexLangevinSimulation.md#3-correct-convergence) for their use. At every sample CL-FTS records the chemical potentials βμ_p of all species (`chemical_potential_history_real`/`_imag`, one row per sample), with `pressure` the osmotic pressure βΠR₀³/C in its virial form (`pressure_history_real`/`_imag`) and, with grand-canonical species, the numbers of chains and ions per reference chain of all species (`number_density_history_real`/`_imag`, the columns of the chemical potentials) ([CL-FTS theory, Section 7](../theory/ComplexLangevinSimulation.md#7-chemical-potential-and-osmotic-pressure)). With `concentrations`, the files `structure_function_NNNNNN.mat` hold the mean of every monomer type and point ion over all steps of the interval, whatever `sample_interval`, shaped like `nx` (`concentration_<name>_real`/`_imag`), with the number of steps `concentration_step_count`; a run continued from a checkpoint without the sums averages from the restart on. Custom callbacks use their own `interval` independently of these built-in measurements.

Field checkpoints use format version 2 and are replaced atomically. They store the full PCG64 state, previous noise, auxiliary fields, concentrations, pending measurement sums/histories, WTMD state, and custom integrator/callback settings and states. Version-1 files continue with default LM and no callbacks. `continue_run(path)` validates the effective physical and numerical settings before restoring the RNG. The output directory, checkpoint interval, maximum final step, verbosity and backend may change; sampling periods, model, integrator settings, named callbacks and WTMD bias settings must match. On a different backend only numerical/statistical equivalence is expected. With `cpu-fftw` a continuation in a new process, like a second run with the same seed, can also differ from the uninterrupted run by rounding (about $`10^{-15}`$ at first, growing as the trajectories separate): FFTW chooses its transform plans by timing candidates, and another process can choose another plan. `cpu-mkl` and `cuda` on the same machine, and continuations within one process, reproduce the run bit for bit. Old unversioned files require `continue_run(path, allow_legacy=True)` and emit a warning because compatibility and pending measurements cannot be verified.

Statistics, structure-function and WTMD files name the measurements of a monomer pair by its two names in sorted order joined with `_`, such as `dH_history_A_B`, and so do the WTMD arrays of checkpoints (`wtmd_I1_A_B`); the pending `dH` histories and structure-function sums of checkpoints have keys made from a hash of the pair (`record_dH_<hash>`, `record_sf_<hash>`). L-FTS and CL-FTS therefore refuse monomer names for which two pairs would share this suffix (`A`, `B_C` together with `A_B`, `C`: both pairs give `A_B_C`), and L-FTS refuses a monomer type named `aux`, whose field would take the key `w_aux` of the auxiliary fields.

MAT files also preserve names that cannot be stored directly as nested structure fields, such as monomer names starting with an underscore or exceeding the MAT field-name limit. Each affected structure stores reversible field identifiers and their original names in `polymerfts_mat_keys_json`. To read these names back, use `decode_mat_fields` on SciPy's simplified output:

```python
from scipy.io import loadmat
from polymerfts.utils.mat_fields import decode_mat_fields

data = decode_mat_fields(loadmat("fields_000100.mat", simplify_cells=True))
```

This applies to SCFT result files as well as FTS output. Ordinary nested names and top-level checkpoint variables keep their existing names; `continue_run()` reads checkpoints directly as before.

See [Numerical Validation](../validation/NumericalValidation.md) for regression coverage, provenance and statistical validation jobs. Both `LFTS` and `CLFTS` accept keyword arguments `integrator=` and `callbacks=`; see [Extensions](../internals/Extensions.md) for their contracts and a runnable example.

With WTMD, a run starts from the bias and statistics that `sim.wtmd` holds: those of WTMD construction, those an earlier run of the object left, or a bias set on `sim.wtmd` before the run. Its arrays `u`, `up` and `I1` (a dict of the monomer pairs) hold $`U`$, $`U'`$ and $`I_1`$ divided by $`C V`$ (`sim.wtmd.CV`, $`\sqrt{\bar{N}}`$ times the volume), while the statistics files (`u`, `up`, `I1_<pair>`) and the checkpoints (`wtmd_u`, `wtmd_up`, `wtmd_I1_<pair>`) store them times $`C V`$, as deep-langevin-fts does; `I0` is the same in both. Divide a bias read from such a file by `sim.wtmd.CV` before setting it. A fresh `run()` starting at step 1 drops the samples that an earlier run left pending (they are not yet in a hill) and keeps the bias and statistics. `continue_run()` restores the bias, statistics and pending samples from the checkpoint; a manual run starting after step 1 keeps them all. A fresh run does not reset the random-number stream; for an independent run, construct a new simulation.

### Compressor

| Parameter | Type | Description |
|-----------|------|-------------|
| `compressor` | dict | Field compressor configuration |

| Key | Type | Description | Typical value |
|-----|------|-------------|---------------|
| `name` | str | Compressor type: `"am"`, `"lr"`, or `"lram"` | Required |
| `max_hist` | int | Anderson mixing history length | `20` |
| `start_error` | float | Error threshold to start AM | `5e-1` |
| `mix_min` | float | Minimum mixing parameter | `0.01` |
| `mix_init` | float | Initial mixing parameter | `0.01` |

For `"am"` and `"lram"`, the keys `max_hist`, `start_error`, `mix_min`, and `mix_init` are **required** (no built-in defaults; omitting one raises `ValidationError`). `"lr"` and `"lram"` require exactly one imaginary auxiliary field and periodic axes or reflecting walls (their Jacobian is measured in the Fourier basis of the box: the FFT along periodic axes, the cosine series along reflecting walls); otherwise, as with absorbing walls, `LFTS` raises `ValidationError`.

### Well-Tempered Metadynamics (Optional)

| Parameter | Type | Description |
|-----------|------|-------------|
| `wtmd` | dict | WTMD configuration (optional) |

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `ell` | float | Finite norm exponent $`\ell \geq 1`$; noninteger values are supported | `4` |
| `kc` | float | Cutoff wavenumber | `6.02` |
| `delta_t` | float | Well-tempering factor $`\Delta T/T`$ | `5.0` |
| `sigma_psi` | float | Gaussian width $`\sigma_\Psi`$ | `0.16` |
| `psi_min` | float | Minimum $`\Psi`$ | `0.0` |
| `psi_max` | float | Maximum $`\Psi`$ | `10.0` |
| `dpsi` | float | Bin width $`d\Psi`$; it must divide `psi_max - psi_min` into a whole number of bins, otherwise `LFTS` raises `ValidationError` | `1e-3` |
| `update_freq` | int | Statistics update frequency | `1000` |
| `recording_period` | int | Data recording frequency | `100000` |

WTMD requires a 3D grid (`nx` with three entries) and a real auxiliary (exchange) field, that is a negative value among the `Eigenvalues` the constructor prints (of the projected interaction matrix, see [Polymer Field Theory](../theory/PolymerFieldTheory.md#2-incompressible-model); for two monomer types, a positive `chi_n`).

At a zero Fourier coefficient the order-parameter derivative is zero for `ell > 1`;
`ell = 1` uses the zero subgradient. Exponents below one are rejected because their
derivative diverges at zero coefficients. A zero bias derivative adds no force.

### Other L-FTS Options

| Parameter | Type | Description |
|-----------|------|-------------|
| `verbose_level` | int | Output verbosity: 0 (no line per Langevin step), 1 (the Langevin step number and one saddle-point summary line per Langevin step), 2 (the step number and one line per saddle-point iteration). Other values raise `ValidationError` |
| `smearing` | dict | (Optional) Finite-range interactions, see [Smearing](#smearing) |
| `use_cupy` | bool | On the `cuda` platform with [CuPy](https://cupy.dev) installed, the saddle-point search keeps its fields in GPU memory as CuPy arrays (default `true`); `false` keeps them in NumPy arrays. Ignored on CPU platforms and without CuPy |

`LFTS(params, random_seed=None)`: pass an integer `random_seed` for reproducible noise.

**`use_cupy`.** The fields stay on the GPU from the first iteration of a saddle-point search to
its last; the Langevin step, the records and the checkpoints still see NumPy arrays. Both settings
agree within rounding, as the means and the error level are summed on the GPU; a search with
smearing amplifies the rounding (to about 1e-6 of the fields after a few steps). A run continued
from a checkpoint may use the other setting. For BCC cells of an AB diblock on a 64³ grid
(discrete chains of 90 beads, `lram`, 7 iterations per step) a Langevin step takes 62.5 ms with
`true` and 72.9 ms with `false` on an A100, and 184 ms and 197 ms on an A10.
CuPy keeps the GPU memory it frees in its memory pool (`cupy.get_default_memory_pool()`).

---

## CL-FTS Parameters

`CLFTS(params, random_seed=None)` (complex Langevin) reads the shared parameters, `langevin` and `recording` exactly as L-FTS does (no `compressor`, `saddle` or `wtmd`: all fields fluctuate, and CL-FTS ignores these keys with a warning), and `verbose_level` (0, 1 or 2; 0 prints nothing per Langevin step, 1 and 2 both print one status line per step), plus:

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `zeta_n` | float | Compressibility parameter; complex Langevin needs a finite value. Give 0 to a neutral solvent of one segment that only serves as the reference chain of point ions: it then has no field ([CL-FTS theory, Section 6](../theory/ComplexLangevinSimulation.md#6-charged-systems)) | `100.0` |
| `dynamic_stabilization` | float | Dynamical stabilization constant αds (Willis & Matsen, *J. Chem. Phys.* **2024**, 161, 244903): adds $`i\,\alpha_{ds}\,\mathrm{Im}[W_-]`$ to the exchange-field force to suppress runaway solutions. `alpha_ds` is accepted as an alias; L-FTS, whose fields have no imaginary parts, ignores either name with a warning. Willis & Matsen used 0.001 at $`\bar{N} = 10^6`$–$`10^7`$ and 0.01–0.02 at $`\bar{N} = 10^5`$; 0.1 already biased their results | `0.0` |
| `smearing` | dict | (Optional) Finite-range interactions, see [Smearing](#smearing); recommended for CL-FTS stability. CL-FTS also accepts one Gaussian length per monomer type | none |
| `electrostatics` | dict | (Optional) Smeared Coulomb interactions, see [Electrostatics](#electrostatics) | none |

### Electrostatics

CL-FTS samples the electrostatic potential; SCFT takes its saddle point ([Electrostatics (Mean Field)](#electrostatics-mean-field)). Charged monomer types interact through the smeared charge density $`c = \sum_i z_i\,(\Gamma_i * \phi_i)`$ with the Coulomb kernel $`E/k^2`$, or the screened kernel $`E/(k^2 + \kappa^2)`$ with `screening_length` ([model](../theory/PolymerFieldTheory.md#5-electrostatic-interactions)). CL-FTS decouples the interaction with a fluctuating electrostatic potential $`\psi`$ ([sampling](../theory/ComplexLangevinSimulation.md#6-charged-systems)). Small ions are either molecules of one segment in `polymers`, which take volume like the other species, or point ions (`ions`), which have no volume and no $`\chi`$ ([model](../theory/PolymerFieldTheory.md#55-point-ions)). Ions that interact with the monomers through $`\chi`$, for example a salt that one block solvates, are therefore molecules of one segment: with discrete chains, a polymer of one block of length `ds` whose monomer type has a valence in `charges` and its pairs in `chi_n` (example below).

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `charges` | dict | Valence per segment of each charged monomer type, `{"A": -0.2, "Na": 1.0}`; other types are neutral | required |
| `bjerrum_length` | float | (CL-FTS) Bjerrum length $`l_B`$ in units of $`R_0`$; the coupling is $`E = 4\pi (l_B/R_0) N^2 \bar{N}^{1/2}`$ with the number of segments $`N`$ of the reference chain (`n_segments`) | — |
| `coupling` | float | The coupling $`E = 4\pi l_B \rho_0 N R_0^2`$ directly, with the physical $`N`$. Give exactly one of `bjerrum_length` and `coupling` | — |
| `n_segments` | float | Number of segments $`N`$ of the reference chain. Discrete chains have $`N = 1/\Delta s`$ (an integer) and need not give it; continuous chains, whose $`\Delta s`$ is a contour step, need it for `bjerrum_length` and `ions` | $`1/\Delta s`$ (discrete) |
| `ions` | dict | (Optional) Point ions, `{"Na": {"valence": 1, "concentration": 0.02, "smearing_length": 0.1}, ...}`: valence, concentration of added salt in ions per segment of the reference density $`\rho_0`$, and Gaussian smearing length in units of $`R_0`$ (positive). In place of `concentration`, `chemical_potential` $`\beta\mu_s`$ makes the species grand canonical, in the convention $`\beta\mu_s = \ln(N c_s) - \ln Q_s`$. Names must differ from the monomer types | none |
| `counterion` | str or None | The canonical point ion that neutralizes the canonical polymers and the given canonical ions: its concentration grows by the net charge divided by its valence. Default: the only canonical ion species whose valence has the opposite sign of the net charge (an error if there are several, none if there is no such species). `None` adds no counterions | automatic |
| `psi_dt_scaling` | float | (CL-FTS) Mobility of $`\psi`$ relative to the auxiliary fields | `1.0` |
| `fixed_charge` | array | (Optional) Fixed charge density $`c_f(\mathbf{r})`$ in charges per segment of the reference density, one value per grid point (as `nx`), for example charged surfaces or particles. It adds to the charge density as given (not smeared) and to the electroneutrality through its mean. `GibbsEnsemble` rejects it | none |
| `screening_length` | float | (Optional) Screening length $`1/\kappa`$ in units of $`R_0`$ of a background electrolyte that is not simulated explicitly: the kernel becomes $`E/(k^2 + \kappa^2)`$. It is the Debye length of the background alone; explicit ions screen in addition ([model](../theory/PolymerFieldTheory.md#54-screened-coulomb-interaction)). Omit it for unscreened charges | none |

**Requirements:**
- Without `screening_length` the system must be electroneutral: $`\sum_i z_i \phi_i + \sum_s z_s c_s = 0`$ with the overall segment fraction $`\phi_i`$ of each type and the point-ion concentrations $`c_s`$, counterions included (to $`10^{-10}`$), plus the mean of `fixed_charge`. With counterions in `polymers`, their fraction follows from the polymer charge; point ions take it automatically (`counterion`). With `screening_length` the background electrolyte screens a net charge. A charged grand-canonical species (polymer or point ion) also lifts the condition: the uniform mode of $`\psi`$ then evolves as the Donnan potential that makes the system neutral ([model](../theory/PolymerFieldTheory.md#6-grand-canonical-species)).
- `smearing` must be given; with per-type Gaussian lengths $`a_i`$ (Born radii) each type has its own $`\Gamma_i(k)`$. Charged types need a positive Gaussian length, since $`a_i = 0`$ leaves point charges.
- Any combination of periodic axes and walls (`bc` reflecting or absorbing; a box that mixes them needs `cn-adi2` or `rs`, and CL-FTS, whose fields are complex, `rs`). Along wall axes the transforms are cosine series, so $`\psi`$ has no normal derivative at the walls, which act as walls of vanishing dielectric constant ([walls](../theory/PolymerFieldTheory.md#53-electrostatic-potential)); the charge structure function, the osmotic pressure and the `etd` integrator need a periodic box. No random copolymers.
- `zeta_n` is finite, as always in CL-FTS.

```python
params["smearing"] = {"type": "gaussian", "a_int": {"A": 0.1, "B": 0.1, "C": 0.15}}
params["electrostatics"] = {"charges": {"A": 0.2, "C": -1.0}, "bjerrum_length": 0.01}

# The same polymers in a salt of point ions: Cl- also neutralizes the charge of A
params["electrostatics"] = {"charges": {"A": 0.2}, "bjerrum_length": 0.01,
                            "ions": {"Na": {"valence": 1, "concentration": 0.02, "smearing_length": 0.1},
                                     "Cl": {"valence": -1, "concentration": 0.02, "smearing_length": 0.1}}}
```

Grand-canonical salt in contact with a reservoir, for example a polyelectrolyte gel, takes chemical potentials instead of concentrations; the Donnan potential $`\psi_0`$ adjusts the numbers of ions:

```python
mu = np.log(N * 0.02)   # c = 0.02 per segment in the reservoir (psi = 0)
params["electrostatics"] = {"charges": {"A": 0.2}, "bjerrum_length": 0.01,
                            "ions": {"Na": {"valence": 1, "chemical_potential": mu, "smearing_length": 0.1},
                                     "Cl": {"valence": -1, "chemical_potential": mu, "smearing_length": 0.1}}}
```

An absent canonical point ion has zero density and energy contribution and chemical potential `-inf`, including when its partition function vanishes. The partition remains available for diagnostics.

The point ions add one chemical potential each to `chemical_potential_history`, after the polymers. [SaltReservoir.py](../../examples/charged/clfts/SaltReservoir.py) runs a charged melt in contact with a salt reservoir.

A salt that the B block of an AB diblock solvates (discrete chains with $`N = 50`$): the cation `P` and the anion `M` are molecules of one segment with their own $`\chi`$, and the diblock takes the remaining volume.

```python
params["segment_lengths"].update({"P": 1.0, "M": 1.0})
params["chi_n"].update({"A,P": 100.0, "A,M": 25.0})   # both prefer B, the cation more
params["polymers"] = [{"volume_fraction": 0.96, "blocks": [{"type": "A", "length": 0.5}, {"type": "B", "length": 0.5}]},
                      {"volume_fraction": 0.02, "blocks": [{"type": "P", "length": 1 / 50}]},
                      {"volume_fraction": 0.02, "blocks": [{"type": "M", "length": 1 / 50}]}]
params["electrostatics"] = {"charges": {"P": 1.0, "M": -1.0}, "coupling": 1e5}
```

[SaltDopedLamella.py](../../examples/charged/scft/SaltDopedLamella.py) relaxes such a lamella in SCFT.

### Gibbs Ensemble

`GibbsEnsemble(params, random_seed=None)` runs two CL-FTS boxes that exchange chains, point ions and volume toward coexisting phases ([theory](../theory/ComplexLangevinSimulation.md#8-gibbs-ensemble)). `params` is a CL-FTS input with the section `gibbs_ensemble`; the volume fractions of `polymers` are not used, `lx` is the cell of both boxes, which stays fixed, and `langevin.max_step` and the recording intervals other than `sample_interval` are set by the cycles and may be left out. The boxes write into `recording.dir`/`box0` and `box1`, and `gibbs_history.json` holds every cycle. `run(initial_fields=None, initial_psi=None)` (one dict for both boxes or a list of two) starts from the boxes of the input and replaces an earlier `gibbs_history.json`; `continue_run()` continues it from an input that may differ only in `gibbs_ensemble.cycles`, in the options of other methods, which CL-FTS ignores, in the keys that the cycles set (the volume fractions of `polymers`, `langevin.max_step`, `recording.dir`, `recording.pressure` and the recording intervals other than `sample_interval`) and in `verbose_level`, `platform`, `reduce_memory` and `aggregate_propagator_computation`, which change how the boxes are computed, not their model; a history written by an earlier version continues only with the input that wrote it. Both return `summary()`, the averages of the second half of the cycles.

| Key | Type | Description | Default |
|-----|------|-------------|---------|
| `boxes` | list | Two dicts with `volume_fractions` (one per polymer, summing to 1), optionally `volume` (of the phase at the start, which fixes the amounts for the lever rule; by default the volume of `lx`) and optionally `ion_concentrations` of the canonical point ions (by default those of `electrostatics` with the counterions of the box) | required |
| `cycles` | int | Number of exchanges | required |
| `cycle_steps` | int | Langevin steps of each box per exchange, a multiple of `recording.sample_interval` | required |
| `exchange_rate` | float | Rate $`r`$ of the exchange | `0.2` |
| `skip_steps` | int | Steps at the start of each cycle left out of the averages (smaller than `cycle_steps`) | `0` |

The polymers must be canonical free chains and the boxes periodic, and every polymer and canonical point ion needs a positive amount in both boxes (leave ions that are absent out of `electrostatics.ions`). Without screening, charged boxes with only canonical point ions must be neutral; charged grand-canonical point ions keep their chemical potential in both boxes and set the Donnan potential of each box, which then need not be neutral by itself. `random_seed` is a non-negative integer.

Gibbs histories record the effective block lengths used for their chain amounts and
exchange potentials, and a continuation needs the same lengths. A history with `lx` in
its boxes does not continue: start a fresh `run()`.

The checkpoints store $`\psi`$ and its random-number stream, and a continuation must use the same electrostatic settings. A run continued by hand with `run(..., start_langevin_step=...)` takes $`\psi`$ through `initial_psi`, for example `psi_real + 1j * psi_imag` of a fields file, and the previous noise of its Leimkuhler-Matthews step through `psi_noise_prev` (zero if omitted); without `initial_psi` $`\psi`$ restarts at zero with a warning. Such a run does not restore the random-number streams; `continue_run()` continues a checkpoint exactly (with `cpu-fftw` in a new process up to rounding, see [Recording](#recording)). [ChargedDiblock.py](../../examples/charged/clfts/ChargedDiblock.py) is a complete script.

---

## Advanced Options

### Memory Management

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `reduce_memory` | bool | Enable checkpoint-based memory saving | `False` |
| `aggregate_propagator_computation` | bool | Let the propagator optimizer merge equivalent propagators of branched/mixed systems (turn off only when per-block concentrations are needed from the C++ API) | `True` |

When `True`:
- Stores only checkpoints every ~$`2\sqrt{N_{tot}}`$ contour steps, i.e. ~$`\sqrt{N_{tot}}/2`$ checkpoints per propagator (where $`N_{tot}`$ is the total number of contour steps)
- Reduces the memory that grows with the grid and the number of contour steps: for `examples/block_copolymer/scft/Gyroid.py` (AB diblock, $`ds = 0.01`$) the GPU memory of the process on an A10 falls from 324 to 252 MiB on its 32³ grid and from 1002 to 390 MiB on a 64³ grid, of which about 232 MiB is the CUDA context. The CUDA checkpoints are kept in pinned host memory, which raises the host memory at 64³ from 270 to 463 MiB. On cpu-mkl the peak host memory at 64³ falls from 762 to 423 MiB
- Increases computation time by 2-4x

`reduce_memory=True` works with every chain model and with space-group symmetry, including **discrete chains combined with a space group**, on both CPU and CUDA (see [SpaceGroup.md](../theory/SpaceGroup.md)).

### Space Group Symmetry

| Parameter | Type | Description |
|-----------|------|-------------|
| `space_group` | dict | Space group constraints (SCFT only; L-FTS and CL-FTS ignore it with a warning) |

```python
"space_group": {
    "symbol": "Im-3m",   # Hermann-Mauguin symbol
    "hall_number": 529        # Hall number (optional)
}
```

The box must match the crystal system of the group: cubic groups need equal `lx` and 90° angles, tetragonal a = b with 90° angles, orthorhombic 90° angles, hexagonal and trigonal groups on hexagonal axes a = b with `"angles": [90, 90, 120]`, rhombohedral-axes settings a = b = c with α = β = γ (box relaxation is not supported for them), monoclinic groups the unique axis perpendicular to the other two (α = γ = 90° for the unique axis b), and triclinic groups any cell. `SCFT` raises `ValidationError` otherwise. A space group needs periodic boundaries in every direction, and a `mask` used with it must have the symmetry of the group (a mask without it is rejected); the reduced-basis integrals weight each orbit by its size times the mask.

**Platform support:**
- **Discrete chains + space group** is supported on both CPU and CUDA platforms, in both standard and `reduce_memory=True` modes.

See [SpaceGroup.md](../theory/SpaceGroup.md) for available space groups.

### Smearing

| Parameter | Type | Description |
|-----------|------|-------------|
| `smearing` | dict | (Optional, SCFT/L-FTS/CL-FTS) Finite-range interactions: the fields are convolved with a smearing function before the propagators and the concentrations before the forces, $`w_\Gamma(k) = w(k)\,\Gamma(k)`$ ([theory](../theory/PolymerFieldTheory.md#4-smeared-interactions)) |

| Type | Keys | $`\Gamma(k)`$ |
|------|------|--------------|
| `{"type": "gaussian", "a_int": a}` | smearing length $`a`$ in units of $`R_0`$ (universality needs $`a \lesssim 0.02 R_0`$) | $`\exp(-a^2 k^2 / 2)`$ |
| `{"type": "gaussian", "a_int": {"A": a_A, ...}}` | CL-FTS only: one length for every monomer type; type $`i`$ is smeared with its own $`\Gamma_i`$, and the structure function of a pair $`i \le j`$ is divided by $`\Gamma_i`$. No random copolymers | $`\exp(-a_i^2 k^2 / 2)`$ |
| `{"type": "sigmoidal", "k_int": k_c, "dk_int": dk}` | cutoff wavenumber $`k_c \gtrsim 20 / R_0`$, transition width $`dk`$ (default 5.0) | $`C_0 [1 - \tanh((k - k_c)/dk)]`$ |

$`k`$ is the physical wavenumber of the cell, including the cell angles. Along an axis with reflecting or absorbing walls the field is smeared in the cosine (DCT-II) basis, i.e. together with its even image across the wall (across an absorbing wall the propagators are odd, so fields and concentrations are even); the two sides of an axis may have different walls. In SCFT box relaxation the kernel follows the box, and the stress includes the derivative of $`\Gamma(k)`$. `SCFT` raises `ValidationError` for `smearing` (and so for `electrostatics`) together with `space_group`. References: Delaney & Fredrickson, *J. Phys. Chem. B* **2016**, 120, 7615; Matsen et al., *J. Chem. Phys.* **2026**, 164, 014905.

### Box Optimization

`relax_cell`, `stress_scale` and `crystal_system` are listed under [SCFT Parameters](#scft-parameters).

**Restrictions:** Stress computation supports periodic, reflecting, and absorbing boundary conditions for real and complex fields, with every method except the real-space `"cn-adi2"`; `SCFT` rejects `relax_cell` with `"cn-adi2"` (`ValidationError`). `"rs"` keeps the cell orthogonal, so `SCFT` rejects `relax_cell` with it in a crystal system whose angles relax (`"Monoclinic"`, `"Triclinic"`, `"Oblique2D"`). With non-periodic boundaries only box lengths can be optimized (angles stay at 90°); discrete-chain stress is exact against d(-lnQ)/dL, continuous-chain stress carries the contour-quadrature error (see docs/theory/StressTensor.md).

### Lattice Angles (Non-orthogonal)

| Parameter | Type | Description | Default |
|-----------|------|-------------|---------|
| `angles` | list[float] | Unit cell angles [α, β, γ] in degrees | `[90, 90, 90]` |

Following crystallographic convention:
- α: angle between **b** and **c**
- β: angle between **a** and **c**
- γ: angle between **a** and **b**

```python
"angles": [90.0, 90.0, 120.0]  # Hexagonal: alpha=90, beta=90, gamma=120
```

A 3D box takes all three angles, a 2D box `[gamma]` or `[90, 90, gamma]`, and a 1D box right angles only (`[90]` or `[90, 90, 90]`); a 1D or 2D box also takes `[]`, an orthogonal cell. `SCFT`, `LFTS` and `CLFTS` raise `ValidationError` for other forms.

Non-orthogonal cells need periodic boundaries in every direction (walls are rejected), and the angles must give a cell that is not nearly flat: the ratio of the cell volume to $`abc`$, $`\sqrt{1 - \cos^2\alpha - \cos^2\beta - \cos^2\gamma + 2\cos\alpha\cos\beta\cos\gamma}`$ ($`\sin\gamma`$ in 2D), must be at least 0.1. With one oblique angle this allows 5.74° to 174.26°. A flatter cell raises an error, also when box relaxation reaches it, because the Fourier modes of a flat cell are expensive to set up and its volume loses precision. Describe such a lattice with its reduced (Niggli) cell, spanned by its shortest vectors, whose angles lie between 60° and 120° and whose volume ratio is at least $`1/\sqrt{2}`$; with a rhombohedral space group, use the hexagonal-axes setting of the group.

### Parameter Files (YAML/JSON)

The parameter dictionary can be read from a file:

```python
from polymerfts import SCFT, LFTS, load_config
calc = SCFT.from_file("gyroid.yaml", max_iter=500)     # keyword arguments override file values
sim  = LFTS.from_file("lamella.yaml", random_seed=12)  # CLFTS.from_file works the same way
params = load_config("gyroid.yaml")                    # just the dictionary
```

The format follows the extension (`.yaml`, `.yml` or `.json`). A string value that uses numpy, such as `lx: ["4.0*np.sqrt(3)/2", 2.0]`, is evaluated as an arithmetic expression: numbers, `+ - * / **`, parentheses, `np.pi`, `np.e` and the one-argument functions `sqrt, cbrt, exp, log, log10, sin, cos, tan, arcsin, arccos, arctan, deg2rad, rad2deg, abs`. Every intermediate value must be a finite real number. Nothing else is executed; any other string containing `np.` is kept as text with a warning. A missing file raises `FileNotFoundError`; an unsupported extension, invalid YAML/JSON, an empty file or content that is not a dictionary raises `ConfigError`.

---

## Example Configurations

### Compatibility with Earlier Parameter Names

SCFT, LFTS and CLFTS accept the following legacy input names. Constructors copy
and normalize the input; `sim.params` and newly saved parameters use the names
documented above. The caller's dictionary is unchanged. Specify one name per
option: supplying both a current name and its alias raises `ValidationError`,
even when their values are equal.

| Earlier name | Current name |
|--------------|--------------|
| `distinct_polymers` | `polymers` |
| `box_is_altering` | `relax_cell` |
| `scale_stress` | `stress_scale` |
| `alpha_ds` | `dynamic_stabilization` |
| `blocks[].fraction` | `blocks[].monomer_fractions` |
| `space_group.number` | `space_group.hall_number` |
| `recording.recording_period` | `recording.checkpoint_interval` |
| `recording.sf_computing_period` | `recording.sample_interval` |
| `recording.sf_recording_period` | `recording.statistics_save_interval` |

Every method ignores `stress_interval` and `fts_consistent_energy`, options of earlier
releases, with one warning: SCFT computes the stress in every iteration of the box
relaxation, and its free energy does not depend on the field means.

Version-1 and version-2 checkpoints written with earlier names can be resumed
using current parameter names. The stored settings hash is verified before
translating aliases for the compatibility comparison. WTMD's separate
`wtmd.recording_period` option keeps its existing name and meaning.

### SCFT Lamellar Phase

```python
params = {
    "nx": [1, 1, 64],
    "lx": [1.0, 1.0, 4.0],
    "chain_model": "continuous",
    "ds": 0.01,
    "segment_lengths": {"A": 1.0, "B": 1.0},
    "chi_n": {"A,B": 20.0},
    "polymers": [{
        "volume_fraction": 1.0,
        "blocks": [
            {"type": "A", "length": 0.5},
            {"type": "B", "length": 0.5}
        ]
    }],
    "numerical_method": "rqm4",
    "relax_cell": False,
    "optimizer": {
        "name": "am",
        "max_hist": 20,
        "start_error": 1e-1,
        "mix_min": 0.1,
        "mix_init": 0.1
    }
}
```

### SCFT Gyroid Phase with Box Optimization

```python
params = {
    "nx": [32, 32, 32],
    "lx": [3.65, 3.65, 3.65],
    "chain_model": "continuous",
    "ds": 0.01,
    "segment_lengths": {"A": 1.0, "B": 1.0},
    "chi_n": {"A,B": 18.0},
    "polymers": [{
        "volume_fraction": 1.0,
        "blocks": [
            {"type": "A", "length": 0.375},
            {"type": "B", "length": 0.625}
        ]
    }],
    "numerical_method": "rqm4",
    "relax_cell": True,
    "stress_scale": 0.5,
    "space_group": {
        "symbol": "Ia-3d",
        "hall_number": 530
    },
    "optimizer": {
        "name": "am",
        "max_hist": 20,
        "start_error": 1e-1,
        "mix_min": 0.1,
        "mix_init": 0.1
    }
}
```

### Non-Periodic Boundaries (Confined Film)

All numerical methods support boundary conditions that are non-periodic in every direction (reflecting or absorbing, chosen per direction): RQM4, RK2 and PS use DCT/DST transforms, while CN-ADI2 and RS use ghost cells. **Mixing** periodic and non-periodic directions, as in the confined-film example below, is supported only by the real-space methods (`"cn-adi2"` for continuous, `"rs"` for discrete chains) — the pseudo-spectral methods raise an error for mixed boundary conditions. `PropagatorSolver.fourier`, which applies smearing in every box and the `lr`/`lram` compressors along periodic axes and reflecting walls, uses the cosine series along every wall, absorbing ones included.

```python
params = {
    "nx": [1, 1, 64],
    "lx": [1.0, 1.0, 4.0],
    "bc": ["periodic", "periodic",
           "periodic", "periodic",
           "reflecting", "reflecting"],  # Confined in z
    "chain_model": "continuous",
    "ds": 0.01,
    "numerical_method": "cn-adi2",  # required for mixed BCs (rqm4/rk2 raise an error)
    # ... other parameters
}
```

---

## Units and Conventions

The unit of length is $`b N_{ref}^{1/2}`$ for both chain models, where:
- $`b`$ is a reference statistical segment length
- $`N_{ref}`$ is a reference polymerization index

Fields are defined as **per reference chain** potential. To obtain **per reference segment** potential, multiply each field by `ds`.

This convention follows [*Macromolecules* **2013**, 46, 8037].
