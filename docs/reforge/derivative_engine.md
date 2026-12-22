# The derivative engine

Design note. Code: `mace_torch/physics/outputs.py`.

The model predicts its observables and never calls autograd. The engine prepares the inputs before the model runs and differentiates afterwards. It has to sit on both sides of the model call because strain must reach every distance the model uses, including those across periodic boundaries.

## Shape

```python
def compute_outputs(model, graph, derivatives, *, differentiated_twice):
    refuse_uncomputable(derivatives)
    leaves = ...      # the differentiated inputs' graph fields, detached, and a zero strain; requiring gradients
    return engine_function(model, graph, leaves, derivatives,
                           differentiated_twice=differentiated_twice)

def engine_function(model, graph, leaves, derivatives, *, differentiated_twice):
    refuse_uncomputable(derivatives)
    graph = {**graph, **leaves}                 # the model reads the leaves
    with gradients_on_if(derivatives or differentiated_twice):
        if "strain" in leaves:
            graph = apply_strain(graph, leaves["strain"])
        output = model(graph)
        ...           # one autograd.grad per differentiated quantity
    return output
```

`compute_outputs` makes the leaves. `engine_function` is what BKD-2 compiles: it creates no leaf and keeps no state, and `derivatives` and `differentiated_twice` are constants of it. It traces as one graph (`fullgraph=True`) once the tracer is told to trace `autograd.grad` (`torch._dynamo.config.trace_autograd_ops`).

An input has the name of its graph field. Its leaf is made from that field and replaces it before the model runs. The strain is the exception: its leaf is the engine's own, made as zeros, and the geometry is strained with it after the replacement. A batch that carries a `strain` is refused, since a derivative at a non-zero strain is not the forces or the stress of the strained structure. The graph the caller passed is never written.

Of the fields the graph always has, only the positions and the strain are inputs. A derivative against another, such as the cell, is refused: the shifts were built from the cell and would not follow it.

## Strain

The `strain` leaf is a general matrix D, of which only the symmetric part is applied. With ε = (D + Dᵀ) / 2 and row vectors, `apply_strain` returns a new graph with:

1. positions r′ = r + rε, each atom with its own structure's ε,
2. cell C′ = C + Cε,
3. shifts recomputed as `unit_shifts @ C′`.

The model forms its edge vectors from these in one place (`nn/edges.py`), so the strain reaches every edge with no change to the model.

The backward pass of a per-atom or per-edge lookup of ε or C′ adds every row back into one entry per structure, which a GPU does slowly when a structure has many rows. So a single structure uses a plain matrix product, and a batch looks the cell up per atom and from there per edge (`cell[batch][sender]`), which splits that sum in two.

## What is computed

One `autograd.grad` call per differentiated quantity, against all the inputs requested for it. For the default catalogue that is one backward pass on the energy for forces and stress together. A quantity that does not depend on one of them, such as an input the model does not read, is an error rather than a derivative of zeros.

Each derivative is stored under its catalogue name as `sign × gradient`. The engine adds one rule: a derivative declared `per_volume`, as the default `stress` is, is divided by the volume. A named derivative against the strain has to say which it is.

| Output | Value | First axis |
| --- | --- | --- |
| `forces` | −∂E/∂r | atoms |
| `stress` | +(∂E/∂D) / V, with V = \|det C′\| | structures |
| `virials` | −∂E/∂D, when the catalogue declares it | structures |

A structure with zero volume or no periodic direction (a molecule, also one in a box) gets zero stress. The division uses 1 in place of its volume, which keeps training gradients finite. Components of 10¹⁰ eV/Å³ or more are set to zero, as in the legacy code. A NaN is kept, unlike there, so that a model whose stress is not a number fails the loss.

## Attached or detached

`differentiated_twice` sets `create_graph` and decides whether the outputs are detached. It is not passed to the model: nothing in the model reads it today, so the forward signature is left alone until BKD-5 has an operation that depends on it.

- `differentiated_twice=True`: everything stays attached. Without derivatives that holds only where the caller has gradients on.
- `differentiated_twice=False`: every output is detached. All together, because one attached tensor keeps the whole graph alive. Without derivatives the model is also called with gradients off, so no graph is built.
- Derivatives are computed under `torch.no_grad()` too, since the engine turns gradients on for the call. Under `torch.inference_mode()` `compute_outputs` raises.
