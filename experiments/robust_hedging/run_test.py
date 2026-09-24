"""Test final, lancé une seule fois : M5c (lambda = 10), walk-forward 2025 et 2026."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from run_methods import *
if __name__ == "__main__":
    seed = int(os.environ["SEED"])
    benchmarks(start="2025-01-01", end="2026-09-30", tag="bench_test")
    evaluate("M5c_reg10", [2025, 2026], start="2025-01-01", end="2026-09-30", seed=seed, tag="TEST_M5c_reg10")
