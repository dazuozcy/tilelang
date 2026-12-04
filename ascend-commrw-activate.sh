#!/usr/bin/env bash
# Usage: source /home/l00970450/zuo/tilelang-fork/ascend-commrw-activate.sh
#
# TileLang x Ascend CommRW environment: the venv toolchain from activate-env.sh
# with the CANN 9.3.0-beta.1 toolkit (compiler + CommRW headers + libhccl) put
# in front of it. The runtime stays at /usr/local/Ascend/cann-9.1.0, which is
# what torch_npu loads; M0 verified both coexist in one process.
#
# Cards default to the idle pair 5,6 (card 4 dropped off the PCIe bus on
# 2026-11-30 22:48 and no longer opens). activate-env.sh forces
# ASCEND_RT_VISIBLE_DEVICES=1, so the override uses its own variable, which
# must be exported BEFORE sourcing (it is read here, not by torchrun):
#   TL_COMM_CARDS=5,6 source .../ascend-commrw-activate.sh
#
# This file lives in the fork (not /tmp) because /tmp/opencode was wiped by the
# machine reboot on 2026-11-30 ~22:25, which took the previous copy with it.

_tl_comm_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$_tl_comm_root/../activate-env.sh" || return 1

_tl_comm_cann="$_tl_comm_root/../Ascend/cann-9.3.0-beta.1"
if [[ ! -x "$_tl_comm_cann/tools/bisheng_compiler/bin/bisheng" ]]; then
    echo "cann-9.3.0-beta.1 toolchain missing at $_tl_comm_cann" >&2
    return 1
fi

export ASCEND_HOME_PATH="$_tl_comm_cann"
export ASCEND_TOOLKIT_HOME="$_tl_comm_cann"
export ASCEND_TOOLKIT_LATEST_HOME="$_tl_comm_cann"
export ASCEND_COMPILER_PATH="$_tl_comm_cann/compiler"
export BISHENG_HOME="$_tl_comm_cann/tools/bisheng_compiler"
# The 9.3 compiler must come first on PATH (tilelang finds `bisheng` via
# BISHENG_HOME, then PATH); drop the 9.2 entries activate-env.sh added.
_tl_comm_path_clean="$(echo "$PATH" | tr ':' '\n' | grep -v "cann-9.2.0/" | paste -sd:)"
export PATH="$_tl_comm_cann/bin:$_tl_comm_cann/tools/bisheng_compiler/bin:$_tl_comm_path_clean"
export ASCEND_RT_VISIBLE_DEVICES="${TL_COMM_CARDS:-5,6}"
# libhccl 9.3.0-beta.1 for the host-side channel API (HcclCommMemReg, ...).
export LD_LIBRARY_PATH="$_tl_comm_cann/lib64:$LD_LIBRARY_PATH"
hash -r
unset _tl_comm_root _tl_comm_cann _tl_comm_path_clean
