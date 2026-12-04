"""FFI APIs for the host side of the communication DSL (HCCL communicator,
memory registration and AIV channels), implemented in
``src/ascend/runtime/ascend_comm.cc``."""

import tvm_ffi

# TVM_REGISTER_GLOBAL("tl.ascend.comm.<name>")
tvm_ffi.init_ffi_api("tl.ascend.comm", __name__)
