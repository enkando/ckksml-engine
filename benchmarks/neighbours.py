"""Times one encrypted request to a nearest-neighbour classifier, the deepest model of ckksml, and its peak memory.

    pip install "ckksml[all-backends]" . && python benchmarks/neighbours.py [--backend ckksml-engine] [--data iris]

120 training samples, 3 neighbours, 128-bit security. The time grows with the training samples, the features and the
groups of samples in the request, so compare backends on the same data and number of samples only. The peak includes the
keys, and is read on Linux and macOS only.
"""

import argparse
import os
import sys
import time
import warnings

import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris
from sklearn.preprocessing import StandardScaler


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

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backend", default="ckksml-engine")
    parser.add_argument("--data", choices=["iris", "breast_cancer"], default="iris")
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    backend = args.backend
    X, y = (load_iris if args.data == "iris" else load_breast_cancer)(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    order = np.random.default_rng(0).permutation(len(X))
    train, test = order[:120], order[120 : 120 + args.samples]
    model = KNeighborsClassifier(n_neighbors=3, ckks_params=CKKSParams(backend=backend))
    model.fit(X[train], y[train]).compile(X[train])
    context = model.fhe_circuit_.context
    group = model.fhe_circuit_.samples_per_group
    print(f"{backend}: {os.cpu_count()} CPUs, {args.data}, ring {context.ring_dim}, depth {context.depth}", flush=True)
    print(f"{group} samples fit in one group", flush=True)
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
