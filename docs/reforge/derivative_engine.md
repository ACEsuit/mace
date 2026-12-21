# The derivative engine

Design note. Code: `mace_torch/physics/outputs.py`.

The model predicts its observables and never calls autograd. The engine prepares the inputs before the model runs and differentiates afterwards. It has to sit on both sides of the model call because strain must reach every distance the model uses, including those across periodic boundaries.

## Shape

```python
def compute_outputs(model, graph, derivatives, *, differentiated_twice):
    refuse_uncomputable(derivatives)
    leaves = ...      # the differentiated graph fields, detached, requiring gradients
    return engine_function(model, graph, leaves, derivatives,
                           differentiated_twice=differentiated_twice)

def engine_function(model, graph, leaves, derivatives, *, differentiated_twice):
    graph = {**graph, **leaves}                 # the model reads the leaves
    if "displacement" in leaves:
        graph = apply_strain(graph, leaves["displacement"])
    output = model(graph)
    ...               # one autograd.grad per differentiated quantity
    return output
```

`compute_outputs` only checks and makes leaves. `engine_function` is what BKD-2 compiles: it creates no leaf and keeps no state, and `derivatives` and `differentiated_twice` are constants of it.

An input's leaf is its graph field, and it replaces that field before the model runs. Two inputs are named differently in the graph today, `pos` (`positions`) and `strain` (`displacement`); one small function, `_graph_key`, holds both and is deleted once the names agree. Strain has two extras: a batch without a `displacement` gets zeros, and the geometry is strained after the replacement. The graph the caller passed is never written.

## Strain

The strain leaf is the `displacement` D. With ε = (D + Dᵀ) / 2 and row vectors, `apply_strain` returns a new graph with:

1. positions r′ = r + rε, each atom with its own structure's ε,
2. cell C′ = C + Cε,
3. shifts recomputed as `unit_shifts @ C′`.

The model forms its edge vectors from these in one place (`nn/edges.py`), so the strain reaches every edge with no change to the model.

The backward pass of a per-atom or per-edge lookup of ε or C′ adds every row back into one entry per structure, which a GPU does slowly when a structure has many rows. So a single structure uses a plain matrix product, and a batch looks the cell up per atom and from there per edge (`cell[batch][sender]`), which splits that sum in two.

## What is computed

One `autograd.grad` call per differentiated quantity, against all the inputs requested for it. For the default catalogue that is one backward pass on the energy for forces and stress together. An input the quantity does not depend on gives zeros.

Each derivative is stored under its catalogue name as `sign × gradient`. The engine adds one rule: the derivative named `stress` is divided by the volume.

| Output | Value | First axis |
| --- | --- | --- |
| `forces` | −∂E/∂r | atoms |
| `stress` | +(∂E/∂D) / V, with V = \|det C′\| | structures |
| `virials` | −∂E/∂D, when the catalogue declares it | structures |

A structure with zero volume or no periodic direction (a molecule, also one in a box) gets zero stress. The division uses 1 in place of its volume, which keeps training gradients finite. Components of 10¹⁰ eV/Å³ or more are set to zero, as in the legacy code.

## Attached or detached

`differentiated_twice` sets `create_graph` and decides whether the outputs are detached. It is not passed to the model: nothing in the model reads it today, so the forward signature is left alone until BKD-5 has an operation that depends on it.

- No derivatives: the model's output is returned as it is. An energy-only run still trains; in inference the caller uses `torch.no_grad()`.
- Derivatives, `differentiated_twice=True`: everything stays attached.
- Derivatives, `differentiated_twice=False`: every output is detached. All together, because one attached tensor keeps the whole graph alive.
