"""Compare the device code of the CommRW matmul-allreduce on two branches.

The baseline is the hand-written kernel of ``feat/ascend-commrw-matmul-allreduce``
(``examples/ascend/distributed/example_matmul_allreduce.py`` there: explicit
``T.comm.*`` calls); this branch writes the same algorithm with the
communication DSL (``example_matmul_allreduce_sugar.py``). Each branch lowers
its kernel to AscendC without an NPU, and this script compares the two
sources. No repository holds both implementations, so it runs once per branch::

    # on this branch
    python examples/ascend/distributed/compare_commrw_codegen.py --dump --out sugar.asc
    # on feat/ascend-commrw-matmul-allreduce
    python examples/ascend/distributed/example_matmul_allreduce.py ...   # (see its --help)
    # back on this branch
    python examples/ascend/distributed/compare_commrw_codegen.py handwritten.asc sugar.asc

What is compared
----------------

1. The data-plane sequence: every CommRW call that moves data or synchronises
   (write, write + notify, signal, wait, drain) in program order. It must be the
   same on both sides: the DSL is a different way to write the same CommRW
   program, not a different program.
2. The control-plane overhead around it, counted per source. These are the
   differences the DSL is designed to make, so they are reported, not asserted:

   - ``commit``: the baseline commits every transfer in its own call
     (``commit = true``); the DSL queues transfers and rings one doorbell per
     channel and queue (``tl_commrw::commit``).
   - ``lock`` / ``unlock``: only the DSL can omit them (a channel driven by
     one program is not locked).
   - per-call ``ctx`` loads: the baseline reads the channel handle from ``ctx``
     inside every call; the DSL binds the handles once at the entry.
   - the status pointer: the baseline passes ``&(ctx[0])`` to every call for
     the per-call error status; the DSL has no error-status word.

Exit status is 0 when the data-plane sequences agree, 1 otherwise.
"""

import argparse
import importlib.util
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# CommRW interface -> (data-plane kind, whether it carries a commit flag)
INTERFACES = {
    "write": ("put", True),
    "write_nbi": ("put", True),
    "write_with_notify": ("put_with_notify", True),
    "write_notify_nbi": ("put_with_notify", True),
    "write_reduce": ("put_reduce", True),
    "write_value": ("signal", True),
    "notify": ("signal", True),
    "wait_flag": ("wait", False),
    "drain": ("drain", False),
    "atomic_faa": ("atomic_add", False),
    "atomic_cas": ("atomic_cas", False),
}
CONTROL = ("commit", "lock", "unlock", "init")

_CALL = re.compile(r"tl_commrw::(\w+)(<(?:[^<>]|<(?:[^<>])*>)*>)?\(", re.S)
_CTX_LOAD = re.compile(r"ctx\[")
_ENTRY_BIND = re.compile(r"^\s*int64_t \w+ = ctx\[[^\]]*\];\s*$")


def calls(source):
    """(interface, template arguments) of every tl_commrw call, in program order."""
    return [(m.group(1), re.sub(r"\s+", "", m.group(2) or "")) for m in _CALL.finditer(source)]


def committed(template):
    """The ``commit`` template argument of a transfer, when it has one."""
    match = re.match(r"<(true|false),", template) or re.search(r",\s*(true|false),\s*tl_commrw::cfg", template)
    return None if match is None else match.group(1) == "true"


def summary(source):
    calls_ = calls(source)
    transfers = [(INTERFACES[name][0], committed(template)) for name, template in calls_ if name in INTERFACES and INTERFACES[name][1]]
    entry_binds = sum(1 for line in source.splitlines() if _ENTRY_BIND.match(line))
    return {
        "data_plane": [INTERFACES[name][0] for name, _ in calls_ if name in INTERFACES],
        "interfaces": Counter(name for name, _ in calls_),
        "inline_commits": sum(1 for _, flag in transfers if flag is True),
        "queued": sum(1 for _, flag in transfers if flag is False),
        "doorbells": sum(1 for name, _ in calls_ if name == "commit"),
        "locks": sum(1 for name, _ in calls_ if name in ("lock", "unlock")),
        # channel handles and remote bases read from ctx; the status pointer is counted apart
        "ctx_loads": len(_CTX_LOAD.findall(source)) - source.count("(&(ctx[0]))"),
        "entry_binds": entry_binds,
        "status_args": source.count("(&(ctx[0]))"),
    }


def load_sugar_kernel(args):
    spec = importlib.util.spec_from_file_location("example_matmul_allreduce_sugar", HERE / "example_matmul_allreduce_sugar.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.matmul_allreduce(
        args.m,
        args.n,
        args.k,
        slots=module.check_shape(args.m, args.n, args.k, args.blocks, args.world),
        blocks=args.blocks,
        variant=args.variant,
        partial_bufs=args.partial_bufs,
        world=args.world,
        rank=args.rank,
        split=args.split,
    )


def dump(args):
    import tilelang
    from tilelang import tvm
    from tilelang.transform import PassConfigKey

    with tvm.transform.PassContext(opt_level=3, config={PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True}):
        source = tilelang.lower(load_sugar_kernel(args), target="ascend", enable_device_compile=False).kernel_source
    Path(args.out).write_text(source)
    print(f"wrote {args.out}")


def compare(baseline_path, sugar_path):
    baseline = summary(Path(baseline_path).read_text())
    sugar = summary(Path(sugar_path).read_text())
    same = baseline["data_plane"] == sugar["data_plane"]
    print(f"data plane ({len(baseline['data_plane'])} vs {len(sugar['data_plane'])} calls): {'IDENTICAL' if same else 'DIFFERENT'}")
    for kind in ("put_with_notify", "put", "signal", "wait", "drain"):
        print(f"  {kind:16s} {baseline['data_plane'].count(kind):4d} {sugar['data_plane'].count(kind):4d}")
    if not same:
        for index, (a, b) in enumerate(zip(baseline["data_plane"], sugar["data_plane"])):
            if a != b:
                print(f"  first difference at call {index}: {a} vs {b}")
                break

    print("\ncontrol plane (designed differences)")
    rows = [
        ("transfer calls with commit = true", baseline["inline_commits"], sugar["inline_commits"]),
        ("transfer calls with commit = false (queued)", baseline["queued"], sugar["queued"]),
        ("doorbells (tl_commrw::commit)", baseline["doorbells"], sugar["doorbells"]),
        ("lock + unlock", baseline["locks"], sugar["locks"]),
        ("ctx loads at the kernel entry", baseline["entry_binds"], sugar["entry_binds"]),
        ("ctx loads inside the calls", baseline["ctx_loads"] - baseline["entry_binds"], sugar["ctx_loads"] - sugar["entry_binds"]),
        ("calls carrying the status pointer &(ctx[0])", baseline["status_args"], sugar["status_args"]),
    ]
    print(f"  {'':48s}{'baseline':>10s}{'DSL':>10s}")
    for name, a, b in rows:
        print(f"  {name:48s}{a:10d}{b:10d}")
    print("  (the baseline's transfer calls carry no commit argument: its wrappers commit inside their body)")
    return same


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dump", action="store_true", help="lower this branch's sugar kernel instead of comparing")
    parser.add_argument("--out", default="sugar.asc", help="where --dump writes the AscendC source")
    parser.add_argument("sources", nargs="*", help="the baseline and the DSL kernel sources (for a comparison)")
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--blocks", type=int, default=16)
    parser.add_argument("--world", type=int, default=2)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--partial-bufs", type=int, default=1)
    parser.add_argument("--variant", choices=("full", "cube", "comm"), default="full")
    args = parser.parse_args()
    if args.dump:
        dump(args)
        return
    if len(args.sources) != 2:
        parser.error("give the baseline and the DSL kernel sources, or --dump")
    sys.exit(0 if compare(*args.sources) else 1)


if __name__ == "__main__":
    main()
