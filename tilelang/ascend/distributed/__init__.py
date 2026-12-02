"""Host-side support for ``T.comm`` kernels on Ascend (``tilelang.ascend.language.comm``).

The control plane lives here: :class:`CommGroup` creates the HCCL
communicator, registers device memory, acquires AIV channels and packs the
``Ctx`` tensor the kernels read. The launch path is unchanged: ``Ctx`` and
every workspace are plain ``T.Tensor`` kernel arguments.
"""

from .comm_group import CommError, CommGroup, RegisteredBuffer

__all__ = ["CommError", "CommGroup", "RegisteredBuffer"]
