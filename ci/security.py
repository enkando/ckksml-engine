"""Checks the largest moduli of the engine with the lattice estimator (github.com/malb/lattice-estimator).

    sage -python ci/security.py --estimator lattice-estimator --bits 128

It reads the limits from ``crates/core/src/security.rs`` and estimates the cost of the known attacks on a key with the
largest modulus of each ring, for a uniform ternary secret and errors of standard deviation 3.19. It fails when an attack
costs less than the requested security, and then says which modulus would reach it.
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from math import log2
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "crates/core/src/security.rs"
LEVELS = (128, 192, 256)


def limits(text):
    """``{log2 of the ring: (limit for 128, for 192 and for 256 bits)}``."""
    rows = re.findall(r"\((\d+), \[(\d+), (\d+), (\d+)\]\)", text)
    return {int(row[0]): tuple(map(int, row[1:])) for row in rows}


def attacks(log_n, modulus_bits):
    """``{attack: log2 of its cost}``."""
    from estimator import LWE, ND

    problem = LWE.Parameters(n=2**log_n, q=2**modulus_bits, Xs=ND.UniformMod(3), Xe=ND.DiscreteGaussian(3.19))
    found = {
        "usvp": LWE.primal_usvp(problem),
        "bdd": LWE.primal_bdd(problem),
        "hybrid": LWE.primal_hybrid(problem),
        "dual": LWE.dual_hybrid(problem),
    }
    return {name: float(log2(cost["rop"])) for name, cost in found.items()}


def check(job):
    log_n, limit, bits = job
    costs = attacks(log_n, limit)
    enough = limit
    if min(costs.values()) < bits:
        low, high = int(limit * 0.9), limit  # low is secure, high is not
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if min(attacks(log_n, middle).values()) >= bits else (low, middle)
        enough = low
    return log_n, limit, costs, enough


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimator", type=Path, required=True, help="folder of the lattice estimator")
    parser.add_argument("--bits", type=int, choices=LEVELS, default=128)
    args = parser.parse_args()
    sys.path.insert(0, str(args.estimator.resolve()))
    table = limits(SOURCE.read_text())
    if not table:
        sys.exit(f"no limits in {SOURCE}")
    jobs = [(log_n, row[LEVELS.index(args.bits)], args.bits) for log_n, row in table.items()]
    weak = 0
    with ProcessPoolExecutor() as pool:
        for log_n, limit, costs, enough in pool.map(check, jobs):
            weakest = min(costs, key=costs.get)
            text = " ".join(f"{name}={cost:.1f}" for name, cost in costs.items())
            print(f"n=2^{log_n} modulus={limit} bits: {costs[weakest]:.1f} ({text})", flush=True)
            if enough < limit:
                weak += 1
                print(f"  below {args.bits} bits; a modulus of {enough} bits reaches them", flush=True)
    if weak:
        sys.exit(f"{weak} of {len(jobs)} limits are too large")


if __name__ == "__main__":
    main()
