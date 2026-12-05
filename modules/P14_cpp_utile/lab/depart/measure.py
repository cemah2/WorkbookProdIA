"""Run a command, then print its wall-clock time and its peak memory (P14 lab, step H).

    python measure.py ./build/trivision_infer --model models/teacher.onnx
    python measure.py python infer.py --model models/teacher.onnx

The peak memory is the largest resident set size (RSS: the RAM actually used) of the
command, read from the operating system when it ends (the same measure as P11's bench).
"""

import os
import subprocess
import sys
import time


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    start = time.perf_counter()
    child = subprocess.Popen(sys.argv[1:])
    _, status, usage = os.wait4(child.pid, 0)
    seconds = time.perf_counter() - start
    code = os.waitstatus_to_exitcode(status)
    memory_mb = usage.ru_maxrss / 1024  # ru_maxrss is in kB on Linux
    print(f"--- wall time {seconds:.2f} s, peak memory {memory_mb:.0f} MB, exit {code}")
    sys.exit(code)


if __name__ == "__main__":
    main()
