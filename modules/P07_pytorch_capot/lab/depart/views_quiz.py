"""Does writing into the result change x? Check your predictions (P07 lab, step B).

Run:  python views_quiz.py
Each case builds y from a fresh x = torch.arange(6.0).reshape(2, 3), writes 100 into y,
and looks at x.
"""

import numpy as np
import torch

CASES = {
    "a": ("y = x[0]", lambda x: x[0]),
    "b": ("y = x.t()", lambda x: x.t()),
    "c": ("y = x.reshape(3, 2)", lambda x: x.reshape(3, 2)),
    "d": ("y = x.t().reshape(6)", lambda x: x.t().reshape(6)),
    "e": ("y = x[:, [0, 2]]", lambda x: x[:, [0, 2]]),
    "f": ("y = x[x > 2]", lambda x: x[x > 2]),
    "g": ("y = x.detach()", lambda x: x.detach()),
    "h": ("y = x.clone()", lambda x: x.clone()),
    "i": ("y = x.flatten()", lambda x: x.flatten()),
    "j": ("y = x.to(torch.float32)", lambda x: x.to(torch.float32)),
}


def main() -> None:
    for key, (code, make) in CASES.items():
        x = torch.arange(6.0).reshape(2, 3)
        y = make(x)
        y[(0,) * y.dim()] = 100.0  # write 100 into y's first element: y[0], y[0, 0]...
        changed = bool((x == 100).any())
        print(f"{key}) {code:<26} x changed: {'yes' if changed else 'no'}")
    a = np.zeros(3)
    t = torch.from_numpy(a)
    t[0] = 100.0
    print(f"k) {'t = torch.from_numpy(a)':<26} a changed: {'yes' if a[0] == 100 else 'no'}")
    a = np.zeros(3)
    t = torch.tensor(a)
    t[0] = 100.0
    print(f"l) {'t = torch.tensor(a)':<26} a changed: {'yes' if a[0] == 100 else 'no'}")


if __name__ == "__main__":
    main()
