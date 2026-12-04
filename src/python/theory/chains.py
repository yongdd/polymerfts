"""The polymer chains of a simulation: reading them from the input, their concentrations, their drawings.

read_chains() reads the input and chain_solver() creates the PropagatorSolver of the chains.
chain_fields() and solve_chains() give the concentrations of the monomer types in given fields, with
what SCFT, LFTS and CLFTS have in common; each of them adds to this what is its own, such as the
electrostatic potential or the grand-canonical chains. partition_functions() gives the Q_p of the chains
and chain_hamiltonian() the Hamiltonian of the auxiliary fields. check_partition_once(),
report_partition_consistency() and check_partition_functions() check the partition functions of the
propagators. prepare_run() starts a run of LFTS or CLFTS: it draws the chains and gives the auxiliary
fields of the first step.
"""

import copy
import itertools
import os
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

import numpy as np

from ..utils.common import as_array
from ..utils.validation import ValidationError, NumericalError, parse_chi_n
from .propagator_solver import PropagatorSolver

DEFAULT_MONOMER_COLORS: List[str] = [
    "red", "blue", "green", "cyan", "magenta", "yellow"
]


def process_polymer_blocks(
    polymer: Dict[str, Any]
) -> List[List[Any]]:
    """Process polymer block definitions into blocks_input format.

    Parameters
    ----------
    polymer : dict
        Polymer dictionary containing 'blocks' list.

    Returns
    -------
    list
        Processed blocks_input list with [type, length, v, u] format, and the
        multiplicity as a fifth entry for blocks that have one. Blocks without
        the vertices v and u (validation.py allows them in all blocks or in none)
        form a linear chain in their order.
    """
    blocks_input = []
    for block in polymer["blocks"]:
        if "v" in block:
            blocks_input.append([block["type"], block["length"], block["v"], block["u"]])
        else:
            blocks_input.append([block["type"], block["length"], len(blocks_input), len(blocks_input) + 1])
        if "multiplicity" in block:
            blocks_input[-1].append(block["multiplicity"])

    return blocks_input


def process_random_copolymer(
    polymer: Dict[str, Any],
    segment_lengths: Dict[str, float]
) -> Optional[Tuple[str, float, Dict[str, float]]]:
    """Process random copolymer definitions.

    Parameters
    ----------
    polymer : dict
        Polymer dictionary potentially containing random copolymer definition.
    segment_lengths : dict
        Current segment lengths dictionary.

    Returns
    -------
    tuple or None
        If random copolymer: (type_string, statistical_segment_length, fraction_dict)
        Otherwise: None

    Raises
    ------
    ValidationError
        If random copolymer definition is invalid (validation.py checks the fractions).
    """
    # Check if this is a random copolymer
    is_random = any("monomer_fractions" in block for block in polymer["blocks"])
    if not is_random:
        return None

    if len(polymer["blocks"]) != 1:
        raise ValidationError("Only single block random copolymer is allowed.")

    fractions = polymer["blocks"][0]["monomer_fractions"]
    statistical_segment_length = 0
    for monomer_type in fractions:
        statistical_segment_length += (
            segment_lengths[monomer_type] ** 2 * fractions[monomer_type]
        )
    statistical_segment_length = np.sqrt(statistical_segment_length)

    random_type_string = polymer["blocks"][0]["type"]
    if random_type_string in segment_lengths:
        raise ValidationError(
            f"The name of random copolymer '{random_type_string}' is already used as a type "
            "in 'segment_lengths' or other random copolymer"
        )

    return (random_type_string, statistical_segment_length, fractions)


def read_chains(params):
    """Monomer types, segment lengths, polymers with their blocks, χN and random copolymers of the input."""
    monomer_types = sorted(list(params["segment_lengths"].keys()))
    segment_lengths = copy.deepcopy(params["segment_lengths"])
    polymers = copy.deepcopy(params["polymers"])

    # Flory-Huggins parameters chi N; pairs the user did not give do not interact
    chi_n = parse_chi_n(params["chi_n"], segment_lengths)
    for pair in itertools.combinations(monomer_types, 2):
        key = ",".join(sorted(pair))
        if key not in chi_n:
            chi_n[key] = 0.0

    # Polymer chains: block connectivity, then random copolymers (one effective monomer type each)
    for polymer in polymers:
        polymer["blocks_input"] = process_polymer_blocks(polymer)
    random_fraction = {}
    for polymer in polymers:
        result = process_random_copolymer(polymer, segment_lengths)
        if result is not None:
            random_type, effective_segment_length, fraction = result
            polymer["block_monomer_types"] = [random_type]
            segment_lengths[random_type] = effective_segment_length
            random_fraction[random_type] = fraction
    return monomer_types, segment_lengths, polymers, chi_n, random_fraction


def chain_solver(params, segment_lengths, polymers, **options):
    """The PropagatorSolver of the chains, with the polymers of read_chains() added.

    The grid, the box, the boundary conditions (default: periodic), the chain model, the numerical
    method and the other solver options come from the input; `options` (space_group, field_type)
    are passed to PropagatorSolver as well. Grand-canonical polymers
    (chemical_potential βμ_p, CL-FTS) get the volume fraction 0: their chains, e^(βμ_p) Q_p per
    reference chain, come from get_concentration_gce.
    """
    bc = params.get("bc", None)
    if bc is None:
        bc = ["periodic"] * (2 * len(params["nx"]))
    arguments = dict(
        nx=params["nx"], lx=params["lx"], ds=params["ds"],
        bond_lengths=segment_lengths, bc=bc,
        chain_model=params["chain_model"],
        numerical_method=params.get("numerical_method", None),   # None: "rqm4", or "ps" for discrete chains
        platform=params.get("platform", "auto"),   # auto: CPU for 1D, CUDA for 2D/3D when available
        reduce_memory=params.get("reduce_memory", False),
        angles=params.get("angles", None),
        aggregate_propagator_computation=params.get("aggregate_propagator_computation", True),
    )
    solver = PropagatorSolver(**(arguments | options))
    for polymer in polymers:
        solver.add_polymer(polymer.get("volume_fraction", 0.0), polymer["blocks_input"],
                           polymer.get("initial_conditions", None))
    return solver


def chain_fields(sim, w):
    """The field of each monomer type in w and of each random copolymer, the mean of its monomer types."""
    w_input = {sim.monomer_types[i]: w[i] for i in range(len(sim.monomer_types))}
    for random_polymer_name, random_fraction in sim.random_fraction.items():
        first = as_array(w[0])
        w_input[random_polymer_name] = np.zeros(sim.prop_solver.n_grid, dtype=np.result_type(first.dtype, np.float64),
                                                like=first)
        for monomer_type, fraction in random_fraction.items():
            w_input[random_polymer_name] += w_input[monomer_type] * fraction
    return w_input


def solve_chains(sim, w_input, q_init=None, stress=False):
    """The concentrations of the monomer types in the fields w_input, and the time they took; with stress
    the propagators also compute their stress (PropagatorSolver.get_stress) in the same pass.

    The fields are smeared before they enter the Boltzmann weights of the propagators (Matsen et al.,
    J. Chem. Phys. 164, 014905 (2026)), and each random copolymer adds to its monomer types.
    """
    elapsed_time = {}
    w_input_for_propagator = sim.smearing.apply_to_dict(w_input)

    # For the given fields, compute propagators
    time_solver_start = time.time()
    sim.prop_solver.compute_propagators(w_input_for_propagator, q_init=q_init)
    elapsed_time["solver"] = time.time() - time_solver_start

    # Compute concentrations for each monomer type
    time_phi_start = time.time()
    phi = {}
    like = next(iter(w_input.values()))   # GPU fields (CuPy) give GPU concentrations
    if stress:
        sim.prop_solver.compute_concentrations_and_stress()
    else:
        sim.prop_solver.compute_concentrations()
    for monomer_type in sim.monomer_types:
        phi[monomer_type] = sim.prop_solver.get_concentration(monomer_type, like=like)

    # Add random copolymer concentration to each monomer type
    for random_polymer_name, random_fraction in sim.random_fraction.items():
        phi[random_polymer_name] = sim.prop_solver.get_concentration(random_polymer_name, like=like)
        for monomer_type, fraction in random_fraction.items():
            phi[monomer_type] += phi[random_polymer_name] * fraction
    elapsed_time["phi"] = time.time() - time_phi_start
    return phi, elapsed_time


def partition_functions(sim):
    """The single-chain partition functions Q_p of the last computed propagators, one per polymer."""
    return [sim.prop_solver.get_partition_function(p) for p in range(sim.prop_solver.get_n_polymer_types())]


def chain_hamiltonian(sim, w_aux, phi_smeared):
    """H of the auxiliary fields w_aux of L-FTS or CL-FTS (with its constant term), from their smeared
    concentrations and the partition functions of the chains, which the last computation of the
    propagators gave; returns H and the partition functions."""
    total_partitions = partition_functions(sim)
    hamiltonian = sim.mpt.compute_hamiltonian(sim.prop_solver.molecules, w_aux, total_partitions, sim.cb,
                                              include_const_term=True, phi=phi_smeared)
    return hamiltonian, total_partitions


def check_partition_once(sim, fields):
    """Partition consistency check (forward vs backward propagators), once per run (NumericalError).

    `fields` is a function that returns the monomer fields of the state for NumericalError.fields;
    it is called only when the check fails.
    """
    if not getattr(sim, "_partition_checked", False):
        sim._partition_checked = True
        if not report_partition_consistency(sim.prop_solver):
            raise NumericalError("Partition consistency check failed (forward/backward mismatch).", fields())


def report_partition_consistency(prop_solver):
    """Print the forward/backward partition error of each polymer; True if all are within tolerance."""
    from .. import _core
    errors = prop_solver.partition_errors()
    print("Relative contour partition error of each polymer: " +
          ", ".join(f"{p}: {error:.3e}" for p, error in enumerate(errors)))
    return all(np.isfinite(error) and error <= _core.PARTITION_TOLERANCE for error in errors)


def check_partition_functions(prop_solver, state, fields=None):
    """Reject an accepted state with a non-positive or non-finite occupied partition (NumericalError).

    With real fields Q is a sum of positive Boltzmann weights. Intermediate iterates can
    still give Q <= 0 (the Richardson extrapolation of rqm4 or Crank-Nicolson steps on a
    coarse grid in strong fields), so only accepted states are checked: the final SCFT
    fields and an L-FTS saddle point whose Hamiltonian, which contains log Q, is not
    finite. An absent canonical polymer contributes no log Q term, including when
    a zero graft makes Q vanish. Complex fields (CL-FTS) have no sign to check.
    `fields` is a function that returns the monomer fields of the state for NumericalError.fields
    (as in check_partition_once), called only when the check fails; without it the error has none.
    """
    if prop_solver.field_type != "real":
        return
    for p in range(prop_solver.get_n_polymer_types()):
        if prop_solver.get_polymer(p).get_volume_fraction() == 0.0:
            continue
        Q = prop_solver.get_partition_function(p)
        if not (np.isfinite(Q) and Q > 0):
            raise NumericalError(
                f"The partition function of polymer {p} is {Q:.6e} at {state}, but with real fields it must "
                "be positive and finite. Either the discretization is too coarse for the fields (refine the "
                "grid or the contour step), or the propagators fell below the round-off level of the spectral "
                "transforms, which is relative to their largest value on the grid (for example strong fields "
                "next to absorbing walls or a grafted source).", None if fields is None else fields())


def prepare_run(sim, initial_fields, restart_data, dtype=np.float64):
    """The start that the runs of L-FTS and CL-FTS share; returns the auxiliary fields of the first step
    and whether they come from the checkpoint.

    The recording directory (which recording_run_status has created) gets the drawings of the chain
    architectures (polymer_<id>.png), unless sim.draw_architectures is False. The auxiliary fields are
    those of the monomer fields initial_fields ({type: flat array of dtype}) with the dropped modes pinned,
    or those that the checkpoint of a continued run (restart_data) stored: transforming its monomer fields
    would not reproduce them bit for bit. The partition consistency is checked again on the first fields
    of the run (check_partition_once).
    """
    if sim.draw_architectures:
        draw_polymer_architectures(sim.polymers, sim.ds, sim.segment_lengths, directory=sim.recording["dir"])
    sim._partition_checked = False
    saved = None if restart_data is None else restart_data.get("w_aux")
    if saved is not None:
        shape = (len(sim.monomer_types), sim.prop_solver.n_grid)
        return np.asarray(saved, dtype=dtype).reshape(shape).copy(), True
    w_aux = sim.mpt.to_aux_fields(np.array([initial_fields[m] for m in sim.monomer_types], dtype=dtype))
    sim.mpt.pin_dropped_fields(w_aux)
    return w_aux, False


def mean_concentrations(sim):
    """Volume-averaged concentration of each monomer type from the chain compositions.

    mean(phi_i) = sum_p (f_p / alpha_p) sum_{blocks b of p} copies_b * length_b * (fraction of i in b).
    Use the native block lengths, including accepted discrete lengths snapped
    to integer multiples of ds, to match the concentration normalization.
    """
    phi_mean = np.zeros(len(sim.monomer_types))
    for p in range(sim.prop_solver.get_n_polymer_types()):
        chain = sim.prop_solver.get_polymer(p)
        for block in chain.get_blocks():
            weight = chain.get_volume_fraction() * block.n_copies * block.contour_length / chain.get_alpha()
            fractions = sim.random_fraction.get(block.monomer_type, {block.monomer_type: 1.0})
            for monomer_type, fraction in fractions.items():
                phi_mean[sim.monomer_types.index(monomer_type)] += weight * fraction
    return phi_mean


def create_monomer_color_dict(
    segment_lengths: Dict[str, float],
    colors: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Create a color dictionary for monomer types.

    Parameters
    ----------
    segment_lengths : dict
        Dictionary mapping monomer types to their statistical segment lengths.
    colors : list of str, optional
        List of color names to use. Defaults to DEFAULT_MONOMER_COLORS.

    Returns
    -------
    dict
        Dictionary mapping monomer types to colors.
    """
    if colors is None:
        colors = DEFAULT_MONOMER_COLORS

    # Colors beyond the list come from a fixed local stream: the same in every run, and the
    # global NumPy random state stays untouched
    extra_colors = np.random.default_rng(0)
    dict_color = {}
    for count, monomer_type in enumerate(segment_lengths.keys()):
        if count < len(colors):
            dict_color[monomer_type] = colors[count]
        else:
            dict_color[monomer_type] = extra_colors.random(3)

    return dict_color


def draw_polymer_architectures(polymers, ds, segment_lengths, prefix="polymer", directory="."):
    """Draw every polymer of a simulation to ``<directory>/<prefix>_<id>.png``.

    SCFT draws them into ``polymer_figure_dir`` when the input gives one; LFTS and CLFTS
    draw them into the recording directory when a run starts. To draw them elsewhere:
    ``draw_polymer_architectures(calc.polymers, calc.ds, calc.segment_lengths, directory=...)``.
    """
    Path(directory).mkdir(parents=True, exist_ok=True)
    dict_color = create_monomer_color_dict(segment_lengths)
    for idx, polymer in enumerate(polymers):
        draw_polymer_architecture(polymer, idx, ds, dict_color,
                                  output_file=os.path.join(directory, f"{prefix}_{idx}.png"))


def draw_polymer_architecture(
    polymer: Dict[str, Any],
    polymer_id: int,
    ds: float,
    dict_color: Dict[str, Any],
    output_file: Optional[str] = None,
    figsize: Tuple[int, int] = (8, 8),
    dpi: int = 100
) -> None:
    """Draw polymer chain architecture as a graph.

    Parameters
    ----------
    polymer : dict
        Polymer dictionary containing 'blocks_input' with block definitions.
    polymer_id : int
        Identifier for the polymer (used in title and filename).
    ds : float
        Contour step size for calculating segment numbers.
    dict_color : dict
        Dictionary mapping monomer types to colors.
    output_file : str, optional
        Output filename. Defaults to "polymer_{id}.png".
    figsize : tuple of int
        Figure size in inches. Defaults to (8, 8).
    dpi : int
        Resolution in dots per inch. Defaults to 100.
    """
    # Make a graph
    import networkx as nx               # imported here: only the drawing needs them
    import matplotlib.pyplot as plt

    G = nx.Graph()
    labels = {}
    multiplied_nodes = set()    # nodes where copies of a block (a fifth entry, its multiplicity) hang
    for block in polymer["blocks_input"]:
        monomer_type, contour_length, v, u = block[:4]
        length = round(contour_length / ds)
        labels[(v, u)] = str(length)
        if len(block) > 4 and block[4] != 1:
            labels[(v, u)] += f" ×{block[4]:.12g}"
            multiplied_nodes.add(v)
        G.add_edge(v, u, weight=length, monomer_type=monomer_type)

    # Set node colors; a chain end that carries copies is a junction
    color_map = []
    for node in G:
        if len(G.edges(node)) == 1 and node not in multiplied_nodes:
            color_map.append('yellow')
        else:
            color_map.append('gray')

    try:
        pos = nx.drawing.nx_agraph.graphviz_layout(G, prog='twopi')
    except ImportError:
        # pygraphviz not available, use spring_layout as fallback
        pos = nx.spring_layout(G)
    edge_colors = [dict_color[G[u][v]['monomer_type']] for u, v in G.edges()]

    plt.figure(figsize=figsize)
    title = f"Polymer ID: {polymer_id:2d},"
    title += f"\nColors of monomers: {dict_color},"
    title += "\nColor of chain ends: 'yellow',"
    title += "\nColor of junctions: 'gray',"
    if multiplied_nodes:
        title += "\n'×m' on a block (v, u): m copies of it and of everything on its u side, attached at v,"
    title += "\nPlease note that the length of each edge is not proportional to the number of monomers in this image."
    plt.title(title)
    nx.draw(G, pos, node_color=color_map, edge_color=edge_colors, width=4, with_labels=True)
    nx.draw_networkx_edge_labels(
        G, pos, edge_labels=labels, rotate=False,
        bbox=dict(boxstyle='round', ec=(1.0, 1.0, 1.0), fc=(1.0, 1.0, 1.0), alpha=0.5)
    )

    if output_file is None:
        output_file = f"polymer_{polymer_id:01d}.png"
    plt.savefig(output_file, dpi=dpi, bbox_inches='tight')
    plt.close()
