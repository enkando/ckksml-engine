"""Times encrypted predictions of ckksml models on each backend, on the same machine.

    pip install "ckksml[all-backends]" . && python benchmarks/models.py [--threads 1] [--repeat 5] [backend ...]

Every model has 128-bit security. The best time of each step is kept, after one prediction that is not timed. The error
is the largest difference between the encrypted result and the same computation without encryption.
"""

import argparse
import json
import os
import platform
import sys
import warnings


def models(params):
    import ckksml.sklearn as cs

    label = {"ckks_params": params, "fhe_output": "label"}
    return {
        "logistic regression, scores": cs.LogisticRegression(ckks_params=params),
        "logistic regression, label": cs.LogisticRegression(**label),
        "support vector machine, rbf": cs.SVC(ckks_params=params, C=0.1),
        "decision tree, depth 3": cs.DecisionTreeClassifier(ckks_params=params, max_depth=3, random_state=0),
        "random forest, 5 of depth 3": cs.RandomForestClassifier(
            ckks_params=params, n_estimators=5, max_depth=3, random_state=0
        ),
        "neural network, 16 hidden": cs.MLPClassifier(
            ckks_params=params, hidden_layer_sizes=(16,), max_iter=300, random_state=0
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("backends", nargs="*", default=["ckksml-engine", "openfhe", "lattigo", "seal"])
    parser.add_argument("--threads", type=int, help="default: all")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--json", help="also write the rows to this file")
    args = parser.parse_args()
    if args.threads:
        os.environ["CKKSML_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = str(args.threads)
    warnings.filterwarnings("ignore")

    import numpy as np
    from ckksml import CKKSParams
    from ckksml.ckks import available_backends, get_library
    from sklearn.datasets import load_breast_cancer
    from sklearn.preprocessing import StandardScaler

    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    sample = X[: args.samples]
    print(f"{platform.processor() or platform.machine()}, {os.cpu_count()} CPUs, {platform.system()}", flush=True)
    header = f"{'model':30}{'backend':15}{'ring':>6}{'encrypt':>10}{'server':>10}{'decrypt':>10}{'error':>10}"
    print(header + "\n" + "-" * len(header), flush=True)
    for backend in set(args.backends) & set(available_backends()):
        used = get_library(backend).current_threads()
        if args.threads and backend != "seal" and used != args.threads:
            parser.error(f"{backend} uses {used} threads")
    rows = []
    for name in models(CKKSParams()):
        for backend in args.backends:
            model = models(CKKSParams(backend=backend))[name]
            try:
                model.fit(X, y).compile(X)
                runs = []
                for _ in range(args.repeat + 1):
                    got = model._raw_predict(sample, "execute")
                    runs.append(dict(model.last_run_))
            except (ImportError, ValueError, RuntimeError) as exc:
                print(f"{name:30}{backend:15}{str(exc).splitlines()[0][:70]}", flush=True)
                continue
            error = float(np.abs(got - model._raw_predict(sample, "simulate")).max())
            best = {step: 1000 * min(run[step] for run in runs[1:]) for step in ("encrypt", "server", "decrypt")}
            ring = model.fhe_circuit_.context.ring_dim.bit_length() - 1
            times = "".join(f"{t:8.1f}ms" for t in best.values())
            print(f"{name:30}{backend:15}{'2^' + str(ring):>6}{times}{error:10.0e}", flush=True)
            rows.append({"model": name, "backend": backend, "log_ring": ring, **best, "error": error})
            del model
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=1)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
