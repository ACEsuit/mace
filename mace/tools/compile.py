from contextlib import contextmanager
from functools import wraps
from typing import Callable, Tuple, Union

try:
    import torch._dynamo as dynamo
except ImportError:
    dynamo = None
import torch
from e3nn import get_optimization_defaults, set_optimization_defaults
from torch import autograd, nn
from torch.fx import symbolic_trace

ModuleFactory = Callable[..., nn.Module]
TypeTuple = Tuple[type, ...]


def check_inductor_cpu(device: Union[str, torch.device]) -> None:
    """Refuse Inductor compilation on CPU where it miscompiles MACE.

    Measured against eager on a rattled structure:
    - torch < 2.7: energies off by ~10 eV even with one thread, and scalar-only
      models fail to compile.
    - torch < 2.14 with more than one thread: Inductor applies the inner loop
      offset twice in vectorized 2D-tiled scatter-adds (pytorch/pytorch#191861),
      which MACE hits in the backward of its edge gathers. Forces come out wrong
      (4e-2 eV/A for scalar-only models) while energies stay exact, and on x86 the
      out-of-bounds writes can corrupt the heap.
    """
    if torch.device(device).type != "cpu":
        return
    version = tuple(
        int(part) for part in torch.__version__.split("+")[0].split(".")[:2]
    )
    if version < (2, 7):
        raise RuntimeError(
            f"torch.compile on CPU with torch {torch.__version__} gives wrong "
            "energies and forces. Upgrade torch to >= 2.14, or run without "
            "compile_mode."
        )
    if version < (2, 14) and torch.get_num_threads() > 1:
        raise RuntimeError(
            f"torch.compile on CPU with torch {torch.__version__} can give wrong "
            "forces (pytorch/pytorch#191861, fixed in torch 2.14). Upgrade torch "
            "to >= 2.14, call torch.set_num_threads(1) before building the model, "
            "or run without compile_mode."
        )


def configure_autograd_for_compile(allow_autograd: bool = True) -> None:
    """Align Dynamo autograd settings with MACE's compile strategy.

    Recent PyTorch releases require `trace_autograd_ops=True` when
    `torch.autograd.grad` is traced into the compiled graph.
    """
    if dynamo is None:
        return

    if allow_autograd:
        dynamo.allow_in_graph(autograd.grad)
        if hasattr(dynamo.config, "trace_autograd_ops"):
            dynamo.config.trace_autograd_ops = True
    else:
        dynamo.disallow_in_graph(autograd.grad)


@contextmanager
def disable_e3nn_codegen():
    """Context manager that disables the legacy PyTorch code generation used in e3nn."""
    init_val = get_optimization_defaults()["jit_script_fx"]
    set_optimization_defaults(jit_script_fx=False)
    yield
    set_optimization_defaults(jit_script_fx=init_val)


def prepare(func: ModuleFactory, allow_autograd: bool = True) -> ModuleFactory:
    """Function transform that prepares a MACE module for torch.compile

    Args:
        func (ModuleFactory): A function that creates an nn.Module
        allow_autograd (bool, optional): Force inductor compiler to inline call to
            `torch.autograd.grad`. Defaults to True.

    Returns:
        ModuleFactory: Decorated function that creates a torch.compile compatible module
    """
    configure_autograd_for_compile(allow_autograd=allow_autograd)

    @wraps(func)
    def wrapper(*args, **kwargs):
        with disable_e3nn_codegen():
            model = func(*args, **kwargs)

        model = simplify(model)
        return model

    return wrapper


_SIMPLIFY_REGISTRY = set()


def simplify_if_compile(module: nn.Module) -> nn.Module:
    """Decorator to register a module for symbolic simplification

    The decorated module will be simplifed using `torch.fx.symbolic_trace`.
    This constrains the module to not have any dynamic control flow, see:

    https://pytorch.org/docs/stable/fx.html#limitations-of-symbolic-tracing

    Args:
        module (nn.Module): the module to register

    Returns:
        nn.Module: registered module
    """
    _SIMPLIFY_REGISTRY.add(module)
    return module


def simplify(module: nn.Module) -> nn.Module:
    """Recursively searches for registered modules to simplify with
    `torch.fx.symbolic_trace` to support compiling with the PyTorch Dynamo compiler.

    Modules are registered with the `simplify_if_compile` decorator and

    Args:
        module (nn.Module): the module to simplify

    Returns:
        nn.Module: the simplified module
    """
    simplify_types = tuple(_SIMPLIFY_REGISTRY)

    for name, child in module.named_children():
        if isinstance(child, simplify_types):
            traced = symbolic_trace(child)
            setattr(module, name, traced)
        else:
            simplify(child)

    return module
