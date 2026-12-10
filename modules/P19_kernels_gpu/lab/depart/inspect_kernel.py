"""P19 lab, step D · Compile YOUR Triton kernels for a T4 (sm_75), without any GPU, and read them.

    python inspect_kernel.py                         # every kernel: registers, shared memory
    python inspect_kernel.py add --show ttir         # the Triton IR of add_kernel
    python inspect_kernel.py add --show ptx          # the PTX (NVIDIA's virtual assembly)
    python inspect_kernel.py matmul --show sass      # the SASS (the T4's real instructions)
    python inspect_kernel.py matmul --block 64 64 32 --warps 4   # other tile sizes
    python inspect_kernel.py matmul --fp16 --count   # the most frequent SASS instructions
    python inspect_kernel.py matmul --fp16 --arch 80 --count      # the same for an A100 (sm_80)
    python inspect_kernel.py add --unaligned --count # without the hints of the launcher

Triton's compiler runs on the CPU: it turns the Python of a kernel into Triton IR (TTIR,
operations on whole blocks), then TritonGPU IR (TTGIR: the same, plus how the blocks are
spread over threads and warps), LLVM IR, PTX and finally a cubin, the binary a T4 would run.
Only running the cubin needs a GPU. The Triton wheel brings NVIDIA's ``ptxas`` (PTX to binary,
which reports the registers used per thread) and ``cuobjdump`` (shows the binary's SASS).

When it launches a kernel, Triton's launcher looks at the arguments and compiles a version for
them: an address that is a multiple of 16 bytes and an integer that is a multiple of 16 are
marked "divisible by 16" (the loads can then fetch 16 bytes at once), and an integer equal to
1 (the last stride of a contiguous matrix) becomes a constant. This script assumes this usual
case (sizes like 4096, contiguous tensors), unless ``--unaligned``.

The kernels come from YOUR katas (``../katas`` or this folder). This script sets
``TRITON_INTERPRET=0`` before importing them: the kernels are compiled, not interpreted.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

os.environ["TRITON_INTERPRET"] = "0"  # compile the kernels, even without a GPU

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "katas"))

import triton  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402

BIN = Path(triton.__file__).parent / "backends" / "nvidia" / "bin"
P = "*fp32"  # a pointer to float32 values
ONES = {"stride_ak", "stride_bn", "stride_cn"}  # 1 for contiguous matrices


def kernels(block: list[int] | None) -> dict:
    """name -> (module, kernel name, signature, constexprs)."""
    bm, bn, bk = block if block and len(block) == 3 else (32, 32, 32)
    return {
        "add": (
            "elementwise",
            "add_kernel",
            {"x_ptr": P, "y_ptr": P, "out_ptr": P, "n_elements": "i32"},
            {"BLOCK_SIZE": (block or [1024])[0]},
        ),
        "bias_gelu": (
            "elementwise",
            "bias_gelu_kernel",
            {"x_ptr": P, "bias_ptr": P, "out_ptr": P, "n_elements": "i32", "n_cols": "i32"},
            {"BLOCK_SIZE": (block or [1024])[0]},
        ),
        "softmax": (
            "softmax",
            "softmax_kernel",
            {
                "out_ptr": P,
                "in_ptr": P,
                "in_row_stride": "i32",
                "out_row_stride": "i32",
                "n_cols": "i32",
            },
            {"BLOCK_SIZE": (block or [1024])[0]},
        ),
        "online_softmax": (
            "softmax",
            "online_softmax_kernel",
            {
                "out_ptr": P,
                "in_ptr": P,
                "in_row_stride": "i32",
                "out_row_stride": "i32",
                "n_cols": "i32",
            },
            {"BLOCK_SIZE": (block or [1024])[0]},
        ),
        "matmul": (
            "matmul",
            "matmul_kernel",
            {
                "a_ptr": P,
                "b_ptr": P,
                "c_ptr": P,
                "M": "i32",
                "N": "i32",
                "K": "i32",
                **{
                    s: "i32"
                    for s in (
                        "stride_am",
                        "stride_ak",
                        "stride_bk",
                        "stride_bn",
                        "stride_cm",
                        "stride_cn",
                    )
                },
            },
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk},
        ),
    }


def compile_kernel(
    name: str, block: list[int] | None, warps: int, fp16: bool, arch: int, hints: bool = True
):
    """Compile one kernel for the GPU generation ``arch`` (75: T4, Turing; 80: A100, Ampere)."""
    module_name, kernel_name, signature, constexprs = kernels(block)[name]
    module = __import__(module_name)
    fn = getattr(module, kernel_name)
    if fp16:
        signature = {k: ("*fp16" if v == P else v) for k, v in signature.items()}
    attrs = {}
    if hints:  # what the launcher would see: aligned tensors, sizes multiple of 16, strides 1
        constexprs = {**constexprs, **{arg: 1 for arg in signature if arg in ONES}}
        signature = {arg: kind for arg, kind in signature.items() if arg not in ONES}
        attrs = {
            (i,): [["tt.divisibility", 16]]
            for i, arg in enumerate(fn.arg_names)
            if arg in signature
        }
    signature = {**signature, **{c: "constexpr" for c in constexprs}}
    signature = {arg: signature[arg] for arg in fn.arg_names}  # in the order of the kernel
    source = ASTSource(fn=fn, signature=signature, constexprs=constexprs, attrs=attrs)
    target = GPUTarget("cuda", arch, 32)  # compute capability, 32 threads per warp
    return triton.compile(source, target=target, options={"num_warps": warps})


def registers(ptx: str, arch: int) -> tuple[int, int]:
    """Registers per thread, and bytes spilled to local memory, reported by ``ptxas -v``.

    A spill: the thread needs more registers than it may use (at most 255), so ptxas stores
    values in "local" memory, which lives in the slow global memory.
    """
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "k.ptx"
        path.write_text(ptx)
        report = subprocess.run(
            [
                str(BIN / "ptxas"),
                "-v",
                "--gpu-name",
                f"sm_{arch}",
                str(path),
                "-o",
                str(path.with_suffix(".cubin")),
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stderr
    used = int(re.search(r"Used (\d+) registers", report).group(1))
    spilled = int(re.search(r"(\d+) bytes spill stores", report).group(1))
    return used, spilled


def sass(cubin: bytes) -> str:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "k.cubin"
        path.write_bytes(cubin)
        return subprocess.run(
            [str(BIN / "cuobjdump"), "--dump-sass", str(path)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout


def readable(code: str) -> list[str]:
    """Drop the notes on source locations (``loc(...)``, ``.loc``): they hide the code."""
    lines = []
    for line in code.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#loc", ".loc", "$L__", "//", "/* 0x")):
            continue
        clean = re.sub(r' loc\("\w+"\(#loc\d*\)\)', "", line.rstrip())  # TTIR, TTGIR
        clean = re.sub(r" loc\(.*\)$", "", clean)
        clean = re.sub(r"\s*/\* 0x[0-9a-f]+ \*/$", "", clean)  # SASS: the binary encoding
        lines.append(clean)
    return lines


# Arithmetic instructions: fused multiply-add, multiply, add (F: float32, H...2: two float16
# at once), and HMMA: a matrix multiply-add on the Tensor Cores.
MATH = ("FFMA", "FMUL", "FADD", "HFMA2", "HMUL2", "HADD2", "HMMA", "MUFU")


def opcodes(listing: list[str]) -> Counter:
    """How many times each SASS instruction appears (``FFMA``, ``LDG.E``, ``HMMA.16816.F32``...)."""
    counts: Counter = Counter()
    for line in listing:
        found = re.match(r"\s*/\*[0-9a-f]+\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", line)
        if found:
            counts[found.group(1)] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", help="add, bias_gelu, softmax, online_softmax, matmul")
    parser.add_argument(
        "--block", type=int, nargs="+", help="BLOCK_SIZE, or BLOCK_M BLOCK_N BLOCK_K"
    )
    parser.add_argument("--warps", type=int, default=4, help="warps per program (num_warps)")
    parser.add_argument("--fp16", action="store_true", help="float16 tensors instead of float32")
    parser.add_argument("--arch", type=int, default=75, help="75: T4 (default); 80: A100")
    parser.add_argument("--unaligned", action="store_true", help="without the launcher's hints")
    parser.add_argument("--show", choices=["ttir", "ttgir", "llir", "ptx", "sass"])
    parser.add_argument("--lines", type=int, default=40, help="lines to print with --show")
    parser.add_argument(
        "--count", action="store_true", help="the 8 most frequent SASS instructions"
    )
    args = parser.parse_args()

    names = args.names or list(kernels(None))
    print(
        f"Triton {triton.__version__}, target sm_{args.arch}, "
        f"{'float16' if args.fp16 else 'float32'}"
    )
    print(
        f"{'kernel':16s} {'constexprs':36s} {'warps':>5s} {'threads':>7s} {'registers':>9s} "
        f"{'spills':>6s} {'shared (bytes)':>14s}"
    )
    for name in names:
        hints = not args.unaligned
        compiled = compile_kernel(name, args.block, args.warps, args.fp16, args.arch, hints)
        constexprs = kernels(args.block)[name][3]
        meta = compiled.metadata
        regs, spilled = registers(compiled.asm["ptx"], args.arch)
        text = ", ".join(f"{k}={v}" for k, v in constexprs.items())
        print(
            f"{name:16s} {text:36s} {meta.num_warps:5d} {meta.num_warps * 32:7d} {regs:9d} "
            f"{spilled:6d} {meta.shared:14d}"
        )
        if args.count:
            counts = opcodes(readable(sass(compiled.asm["cubin"])))
            print("  SASS: " + ", ".join(f"{op} x{n}" for op, n in counts.most_common(8)))
            math = {op: n for op, n in counts.items() if op.startswith(MATH)}
            print("  arithmetic: " + ", ".join(f"{op} x{n}" for op, n in sorted(math.items())))
        if args.show:
            code = sass(compiled.asm["cubin"]) if args.show == "sass" else compiled.asm[args.show]
            lines = readable(code)
            print(f"\n--- {args.show} of {name} ({len(lines)} lines; the first {args.lines}) ---")
            print("\n".join(lines[: args.lines]))
            print()


if __name__ == "__main__":
    main()
