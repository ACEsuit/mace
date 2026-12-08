import torch

from mace.tools import torch_geometric


def _zeros_with_size0(tensor: torch.Tensor, size0: int) -> torch.Tensor:
    if tensor.dim() == 0:
        return torch.zeros_like(tensor)
    shape = list(tensor.shape)
    shape[0] = size0
    return torch.zeros(shape, dtype=tensor.dtype, device=tensor.device)


def fake_atom_positions(
    num_atoms: int, cell_scale: float, like: torch.Tensor
) -> torch.Tensor:
    """Fake atoms ``cell_scale`` apart along x, which their self-loop edges
    (shifted by ``cell_scale``) never see. Stacked at one point they made the
    les real-space sum 0/0, and the NaN reached every real force through
    get_symmetric_displacement's positions.sum() * 0."""
    positions = torch.zeros(num_atoms, 3, dtype=like.dtype, device=like.device)
    positions[:, 0] = cell_scale * torch.arange(
        num_atoms, dtype=like.dtype, device=like.device
    )
    return positions


# Model outputs with one row per graph or per atom, the rows from which
# consumers strip those of padding graphs and atoms; others pass through
GRAPH_LEVEL_OUTPUTS = frozenset(
    {
        "energy",
        "stress",
        "virials",
        "dipole",
        "polarizability",
        "polarizability_sh",
        "displacement",
        "contributions",
        # PolarMACE energy terms and per-structure inputs
        "interaction_energy",
        "electrostatic_energy",
        "electron_energy",
        "total_charge",
        "fermi_level",
        "external_field",
    }
)
ATOM_LEVEL_OUTPUTS = frozenset(
    {
        "node_energy",
        "forces",
        "charges",
        "charges_history",
        "atomic_stresses",
        "atomic_virials",
        "atomic_dipoles",
        "node_feats",
        "fukui_functions",
        "spins",
        "spin_density",
        "density_coefficients",
        "spin_charge_density",
        # LES outputs. BEC, latent_alphas and latent_kappas are the three that
        # reach MACECalculator.results; the rest are listed so a future
        # consumer does not inherit padded rows.
        "BEC",
        "latent_alphas",
        "latent_kappas",
        "latent_charges",
        "latent_dipoles",
        "latent_quads",
    }
)


# Graph-level keys whose leading axis can equal a graph's atom or edge count:
# rcell (3, 3) for 3 atoms, external_field (1, 3) for one atom
_GRAPH_LEVEL_TENSOR_KEYS = {
    "cell",
    "rcell",
    "external_field",
    "pbc",
    "stress",
    "virials",
    "dipole",
    "polarizability",
    "polarizability_sh",
    "polarizability_weight",
    "dipole_weight",
}


def build_fake_padding_graph(
    reference_graph, num_atoms: int, num_edges: int, r_max: float
):
    """Build a fake graph used to pad a batch to fixed atom/edge counts."""
    if num_atoms <= 0:
        raise ValueError("Padding graph requires at least one fake atom.")

    real_num_atoms = int(reference_graph["node_attrs"].shape[0])
    real_num_edges = int(reference_graph["edge_index"].shape[1])

    fake_graph = torch_geometric.data.Data.from_dict(
        {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in reference_graph.to_dict().items()
        }
    )

    node_attrs = _zeros_with_size0(fake_graph["node_attrs"], num_atoms)
    node_attrs[:, 0] = 1.0
    fake_graph["node_attrs"] = node_attrs
    for key in ("forces", "charges"):
        if (
            key in fake_graph
            and torch.is_tensor(fake_graph[key])
            and fake_graph[key].dim() > 0
        ):
            fake_graph[key] = _zeros_with_size0(fake_graph[key], num_atoms)

    # Pad other per-node / per-edge tensor fields generically so new AtomicData keys
    # usually don't require changing this helper.
    for key, value in fake_graph.to_dict().items():
        if (
            key
            in {
                "edge_index",
                "node_attrs",
                "positions",
                "forces",
                "charges",
                "shifts",
                "unit_shifts",
            }
            or key in _GRAPH_LEVEL_TENSOR_KEYS
            or not torch.is_tensor(value)
            or value.dim() == 0
        ):
            continue
        if value.shape[0] == real_num_edges and (
            value.shape[0] != real_num_atoms or "edge" in key
        ):
            fake_graph[key] = _zeros_with_size0(value, num_edges)
        elif value.shape[0] == real_num_atoms:
            fake_graph[key] = _zeros_with_size0(value, num_atoms)

    # Self-loop edges on the last fake atom.  Combined with shifts at
    # 2*r_max the edge length is always >= r_max so PolynomialCutoff
    # returns exactly 0, contributing nothing to the real computation.
    # This mirrors the isolated-system padding used in the TorchSim wrapper.
    edge_index = torch.zeros(
        (2, num_edges),
        dtype=reference_graph["edge_index"].dtype,
        device=reference_graph["edge_index"].device,
    )
    if num_edges > 0:
        last_atom = num_atoms - 1
        edge_index[0] = last_atom
        edge_index[1] = last_atom
    fake_graph["edge_index"] = edge_index

    cell_scale = max(float(r_max) * 2.0, 1.0)
    fake_graph["positions"] = fake_atom_positions(
        num_atoms, cell_scale, like=fake_graph["positions"]
    )

    for key in ("shifts", "unit_shifts"):
        if key in fake_graph and torch.is_tensor(fake_graph[key]):
            t = _zeros_with_size0(fake_graph[key], num_edges)
            if num_edges > 0:
                if key == "unit_shifts":
                    t[:, 0] = 1.0
                elif key == "shifts":
                    t[:, 0] = cell_scale
            fake_graph[key] = t

    cell_ref = reference_graph["cell"]
    fake_graph["cell"] = (
        torch.eye(3, dtype=cell_ref.dtype, device=cell_ref.device) * cell_scale
    )
    if "pbc" in fake_graph and torch.is_tensor(fake_graph["pbc"]):
        fake_graph["pbc"] = torch.zeros_like(fake_graph["pbc"], dtype=torch.bool)

    if "total_charge" in fake_graph and torch.is_tensor(fake_graph["total_charge"]):
        fake_graph["total_charge"] = torch.zeros_like(fake_graph["total_charge"])
    if "total_spin" in fake_graph and torch.is_tensor(fake_graph["total_spin"]):
        fake_graph["total_spin"] = torch.ones_like(fake_graph["total_spin"])

    fake_graph.num_nodes = num_atoms
    return fake_graph
