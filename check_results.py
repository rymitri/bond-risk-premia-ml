"""Compare freshly computed tables (results/tables/) with the manuscript's tables (results/expected/).

Every number must agree within TOL percentage points; Clark-West significance stars must match exactly.
Exit code 0 = all tables reproduce the manuscript.
"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
NEW, EXP = ROOT / "results" / "tables", ROOT / "results" / "expected"
# Allowed gap: 0.3 for numbers in percent (R², returns), 0.02 for small numbers (Sharpe ratios,
# p-values, importance shares). Different CPUs and maths libraries round the last digits of the PCA and
# neural-network calculations slightly differently; on Google Colab one PCR-M cell moves by 0.2 points.
# The manuscript reports these R² values to one decimal and mostly as averages across maturities.
def tol(a: float, b: float) -> float:
    return 0.3 if max(abs(a), abs(b)) >= 5 else 0.02


def split(x):
    """'-28.8**' -> (-28.8, '**'); plain numbers -> (value, '')."""
    s = str(x).replace("−", "-")
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)\s*(\**)\s*", s)
    return (float(m.group(1)), m.group(2)) if m else (None, s)


ok = True
for exp_path in sorted(EXP.glob("*.csv")):
    new_path = NEW / exp_path.name
    if not new_path.exists():
        print(f"MISSING  {exp_path.name}")
        ok = False
        continue
    a, b = pd.read_csv(exp_path, dtype=str), pd.read_csv(new_path, dtype=str)
    if a.shape != b.shape:
        print(f"DIFF     {exp_path.name}: shape {b.shape} vs expected {a.shape}")
        ok = False
        continue
    worst, problems = 0.0, []
    for i in range(a.shape[0]):
        for j in range(a.shape[1]):
            (va, sa), (vb, sb) = split(a.iat[i, j]), split(b.iat[i, j])
            if va is None or vb is None:
                if str(a.iat[i, j]) != str(b.iat[i, j]) and not (a.iat[i, j] != a.iat[i, j] and b.iat[i, j] != b.iat[i, j]):
                    problems.append((a.iat[i, 0], a.columns[j], a.iat[i, j], b.iat[i, j]))
                continue
            worst = max(worst, abs(va - vb))
            if abs(va - vb) > tol(va, vb) or sa != sb:
                problems.append((a.iat[i, 0], a.columns[j], a.iat[i, j], b.iat[i, j]))
    status = "MATCH" if not problems else "DIFF"
    ok &= not problems
    print(f"{status:8} {exp_path.name}  (largest difference {worst:.2f})")
    for row, col, e, n in problems[:5]:
        print(f"           {row} / {col}: expected {e}, got {n}")

print("\nAll tables reproduce the manuscript." if ok else "\nSome tables differ from the manuscript (see above).")
sys.exit(0 if ok else 1)
