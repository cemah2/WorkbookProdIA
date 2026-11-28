"""Look inside tensors: storage, shape, strides, offset (P07 lab, step B).

Run:  python anatomy.py
"""

import torch


def describe(name: str, t: torch.Tensor, base: torch.Tensor) -> None:
    """Print the anatomy of t, and whether it shares the storage of base."""
    shares = t.untyped_storage().data_ptr() == base.untyped_storage().data_ptr()
    print(
        f"{name:<18} shape={tuple(t.shape)!s:<10} stride={t.stride()!s:<9} "
        f"offset={t.storage_offset():<3} contiguous={t.is_contiguous()!s:<5} "
        f"shares x's storage={shares}"
    )


def main() -> None:
    x = torch.arange(12.0).reshape(3, 4)
    print(x)
    print(
        f"storage: {x.untyped_storage().nbytes()} bytes = {x.nelement()} elements "
        f"x {x.element_size()} bytes ({x.dtype})\n"
    )
    views = {
        "x": x,
        "x.t()": x.t(),
        "x[1]": x[1],
        "x[:, 1]": x[:, 1],
        "x[1:, 2:]": x[1:, 2:],
        "x[::2]": x[::2],
        "x.view(4, 3)": x.view(4, 3),
        "x.unsqueeze(0)": x.unsqueeze(0),
        "x[1].expand(5, 4)": x[1].expand(5, 4),
        "x.t().reshape(12)": x.t().reshape(12),
        "x.t().contiguous()": x.t().contiguous(),
        "x[[0, 2]]": x[[0, 2]],
    }
    for name, view in views.items():
        describe(name, view, x)


if __name__ == "__main__":
    main()
