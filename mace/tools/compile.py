from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Dict, Optional, Tuple, Union

try:
    import torch._dynamo as dynamo
except ImportError:
    dynamo = None
import torch
from e3nn import get_optimization_defaults, set_optimization_defaults
from torch import autograd, nn
from torch.fx import symbolic_trace
from torch.torch_version import TorchVersion

ModuleFactory = Callable[..., nn.Module]
TypeTuple = Tuple[type, ...]


def compile_kwargs(
    device: Union[str, torch.device], mode: Optional[str]
) -> Dict[str, Any]:
    """torch.compile kwargs that keep Inductor from miscompiling MACE on CPU
    (measured against eager):

    - torch < 2.7: wrong energies even with one thread, so CPU compile is refused.
    - torch < 2.14: multi-threaded C++ kernels apply an atomic-add offset twice
      (pytorch/pytorch#191861), giving wrong forces for scalar-only models. Pin
      this model's Inductor kernels to one thread; eager ops keep all threads.
    """
    version = TorchVersion(torch.__version__)
    if torch.device(device).type != "cpu" or version >= "2.14":
        return {"mode": mode}
    if version < "2.7":
        raise RuntimeError(
            f"torch.compile on CPU with torch {version} gives wrong energies and "
            "forces. Upgrade torch to >= 2.7, or run without compile_mode."
        )
    from torch._inductor import list_mode_options

    # torch.compile takes mode or options, not both. Options stay with this
    # model and apply to every (re)compile, whatever the thread count then is.
    return {"options": {**list_mode_options(mode), "cpp.threads": 1}}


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

    The decorated module will be simplified using `torch.fx.symbolic_trace`.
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
