"""Host-side support for communication DSL kernels on Ascend
(``tilelang.ascend.language.comm_sugar``: ``with T.team_scope(...)``).

The control plane lives here: :class:`CommGroup` creates the HCCL
communicator, registers device memory, acquires AIV channels and packs the
``ctx`` tensor the kernels bind at the entry of ``T.team_scope``. The launch
path is unchanged: ``ctx`` and every workspace are plain ``T.Tensor`` kernel
arguments.
"""

from .comm_group import CommError, CommGroup, RegisteredBuffer

__all__ = ["CommError", "CommGroup", "RegisteredBuffer"]
