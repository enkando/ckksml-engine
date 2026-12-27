"""Checks the largest moduli of the engine with the lattice estimator (github.com/malb/lattice-estimator).

    sage -python ci/security.py --estimator lattice-estimator --ring 15 --bits 128

It reads the limits from ``crates/core/src/security.rs`` and estimates the cost of the known attacks on a key with the
largest modulus of a ring, for a uniform ternary secret and errors of standard deviation 3.19. It fails when an
attack costs less than the requested security, and then says which modulus would reach it.
"""

import argparse
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import log2
from pathlib import Path

SOURCE = Path(__file__).parents[1] / "crates/core/src/security.rs"
LEVELS = (128, 192, 256)
#: functions of the estimator
ATTACKS = ("primal_usvp", "primal_bdd", "primal_hybrid", "dual_hybrid")


def limits(text):
    """``{log2 of the ring: (limit for 128, for 192 and for 256 bits)}``."""
    rows = re.findall(r"\((\d+), \[(\d+), (\d+), (\d+)\]\)", text)
    return {int(row[0]): tuple(map(int, row[1:])) for row in rows}


def attack(job):
    """``(name, log2 of the cost)`` of one attack."""
    name, log_n, modulus_bits = job
    from estimator import LWE, ND

    problem = LWE.Parameters(n=2**log_n, q=2**modulus_bits, Xs=ND.UniformMod(3), Xe=ND.DiscreteGaussian(3.19))
    return name, float(log2(getattr(LWE, name)(problem)["rop"]))


def largest_modulus(name, log_n, limit, bits):
    """Bits of the largest modulus with which an attack costs enough, below ``limit``, which is too large."""
    low, high = int(limit * 0.8), limit
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (middle, high) if attack((name, log_n, middle))[1] >= bits else (low, middle)
    return low


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--estimator", type=Path, required=True, help="folder of the lattice estimator")
    parser.add_argument("--bits", type=int, choices=LEVELS, default=128)
    parser.add_argument("--ring", type=int, required=True, help="log2 of the number of coefficients")
    args = parser.parse_args()
    sys.path.insert(0, str(args.estimator.resolve()))
    limit = limits(SOURCE.read_text())[args.ring][LEVELS.index(args.bits)]
    print(f"n=2^{args.ring}, modulus of {limit} bits", flush=True)
    weak = []
    with ProcessPoolExecutor() as pool:
        for done in as_completed([pool.submit(attack, (name, args.ring, limit)) for name in ATTACKS]):
            name, cost = done.result()
            print(f"  {name}: 2^{cost:.1f}", flush=True)
            if cost < args.bits:
                weak.append(name)
    if weak:
        enough = min(largest_modulus(name, args.ring, limit, args.bits) for name in weak)
        sys.exit(f"below {args.bits} bits: a modulus of {enough} bits reaches them")


if __name__ == "__main__":
    main()
