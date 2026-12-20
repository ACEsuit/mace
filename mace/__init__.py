import torch
from torch.torch_version import TorchVersion

from .__version__ import __version__

# e3nn 0.4.4 loads its Wigner constants with a bare torch.load, and that file
# holds slice objects, which the safe unpickler (default since torch 2.6)
# rejects. Allowlist just slice; MACE's own pickled models pass
# weights_only=False where they are loaded.
torch.serialization.add_safe_globals([slice])

# torch 2.13 and 2.14 send a CUDA bmm with inner dimension 1 to a Triton kernel
# whose int32 offsets overflow once the output passes 2**31 elements: it then
# returns wrong values without an error and writes outside its output
# (pytorch/pytorch#202202, fixed in 2.15). The backward pass of the symmetric
# contraction reaches that size at a few thousand atoms. Fall back to cuBLAS.
# Remove once torch >= 2.15 is required.
if "2.13" <= TorchVersion(torch.__version__) < "2.15":
    from torch._native.registry import deregister_op_overrides

    deregister_op_overrides(disable_op_symbols="bmm")
