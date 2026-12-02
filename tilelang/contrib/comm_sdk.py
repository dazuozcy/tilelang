"""Locate the CANN CommRW device headers (``asccomm/asccomm.h``).

``T.comm.*`` kernels emit calls into ``tl_commrw::`` (see
``src/tl_templates/ascend/commrw.h``), which includes the toolkit's
``asccomm/asccomm.h``. That header lives under ``asc/include/comm_api/aicore``
of the CANN toolkit and is not on bisheng's default include path, so kernels
using it need one extra ``-I``.
"""

from __future__ import annotations

import os

from tilelang.contrib import bisheng
from tilelang.env import env

# Relative location of the public CommRW device header inside a toolkit root.
ASCCOMM_HEADER = "asc/include/comm_api/aicore/asccomm/asccomm.h"
# The directory that has to go on the include path for `#include "asccomm/asccomm.h"`.
ASCCOMM_INCLUDE_DIR = "asc/include/comm_api/aicore"


def _candidate_roots() -> list[str]:
    """Toolkit roots to probe, most specific first."""
    roots: list[str] = []
    if env.ASCEND_COMM_SDK:
        roots.append(env.ASCEND_COMM_SDK)
    cann_home = bisheng.get_cann_home()
    if cann_home:
        roots.append(cann_home)
    return roots


def find_sdk_root() -> str | None:
    """Return the first toolkit root that contains the CommRW header, else None."""
    for root in _candidate_roots():
        if root and os.path.isfile(os.path.join(root, ASCCOMM_HEADER)):
            return root
    return None


def is_available() -> bool:
    """Whether the CommRW device headers can be found."""
    return find_sdk_root() is not None


def missing_sdk_message() -> str:
    """Actionable error text for a kernel that uses ``T.comm.*`` without an SDK."""
    return (
        "T.comm.* needs the CANN CommRW device headers, but "
        f"'{ASCCOMM_HEADER}' was not found. Set TL_ASCEND_COMM_SDK to a CANN toolkit root "
        f"that ships it (probed: {_candidate_roots() or 'no ASCEND_HOME_PATH set'})."
    )


def compile_options() -> list[str]:
    """Extra bisheng options CommRW kernels need: the include path and one define.

    ``asccomm.h`` pulls in ``<kernel_operator.h>``. Under TileLang's
    ``-std=c++20`` that header chain trips over libstdc++'s concepts-gated
    ``std::pair`` assignment operators (redeclaration errors in ``stl_pair.h``);
    undefining ``__cpp_concepts`` for the device compilation selects the
    non-concepts overload set. The flag only influences libstdc++ headers.

    Raises
    ------
    FileNotFoundError
        If no toolkit root provides the CommRW headers.
    """
    root = find_sdk_root()
    if root is None:
        raise FileNotFoundError(missing_sdk_message())
    return ["-I" + os.path.join(root, ASCCOMM_INCLUDE_DIR), "-U__cpp_concepts"]
