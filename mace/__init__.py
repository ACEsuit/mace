import torch

from .__version__ import __version__

# e3nn 0.4.4 loads its Wigner constants with a bare torch.load, and that file
# holds slice objects, which the safe unpickler (default since torch 2.6)
# rejects. Allowlist just slice; MACE's own pickled models pass
# weights_only=False where they are loaded.
torch.serialization.add_safe_globals([slice])
