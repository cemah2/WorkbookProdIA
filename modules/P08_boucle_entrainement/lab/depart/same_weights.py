"""Compare two weight files tensor by tensor (P08 lab, step F).

python same_weights.py ckpt/baseline/final_weights.pt ckpt/resumed/final_weights.pt
"""

import sys

import torch


def main(path_a: str, path_b: str) -> int:
    a = torch.load(path_a, weights_only=True)
    b = torch.load(path_b, weights_only=True)
    if a.keys() != b.keys():
        print("different tensor names: not the same architecture")
        return 2
    different = {name: (a[name].double() - b[name].double()).abs().max().item()
                 for name in a if not torch.equal(a[name], b[name])}  # fmt: skip
    if not different:
        print(
            f"identical to the bit: {len(a)} tensors, {sum(t.numel() for t in a.values())} values"
        )
        return 0
    print(f"{len(different)} of {len(a)} tensors differ; largest gaps:")
    for name, gap in sorted(different.items(), key=lambda item: -item[1])[:5]:
        print(f"   {name}: {gap:.3g}")
    return 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
