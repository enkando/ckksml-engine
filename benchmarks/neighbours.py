"""Times one encrypted request to a nearest-neighbour classifier, the deepest model of ckksml, and its peak memory.

    pip install "ckksml[all-backends]" . && python benchmarks/neighbours.py [ckksml-engine]

120 training samples of iris, 3 neighbours, 128-bit security. Other backends take from half an hour to hours, and up to
29 GiB of memory. The peak includes the keys, and is read on Linux and macOS only.
"""

import os
import sys
import time
import warnings

import numpy as np
from sklearn.datasets import load_iris


def peak():
    try:
        import resource
    except ImportError:
        return float("nan")
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**30


def main():
    warnings.filterwarnings("ignore")
    from ckksml import CKKSParams
    from ckksml.sklearn import KNeighborsClassifier

    backend = sys.argv[1] if len(sys.argv) > 1 else "ckksml-engine"
    X, y = load_iris(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(X))
    train, test = order[:120], order[120:124]
    model = KNeighborsClassifier(n_neighbors=3, ckks_params=CKKSParams(backend=backend))
    model.fit(X[train], y[train]).compile(X[train])
    context = model.fhe_circuit_.context
    print(f"{backend}: {os.cpu_count()} CPUs, ring {context.ring_dim}, depth {context.depth}", flush=True)
    start = time.perf_counter()
    model.fhe_circuit_.keygen()
    print(f"keys {time.perf_counter() - start:.0f} s, peak {peak():.1f} GiB", flush=True)
    got = model.predict(X[test], fhe="execute")
    run = model.last_run_
    print(f"server {run['server']:.0f} s for {len(test)} samples, peak {peak():.1f} GiB", flush=True)
    agree = np.array_equal(got, model.predict(X[test], fhe="disable"))
    print("the classes are those of the clear model" if agree else "the classes differ from the clear model")
    return 0 if agree else 1


if __name__ == "__main__":
    sys.exit(main())
