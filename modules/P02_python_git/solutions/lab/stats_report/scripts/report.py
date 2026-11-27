"""Print a tiny report on a list of numbers: python scripts/report.py 3 5 10"""

import sys

from stats_utils import mean, spread

values = [float(v) for v in sys.argv[1:]]
print(f"mean={mean(values):.2f} spread={spread(values):.2f}")
