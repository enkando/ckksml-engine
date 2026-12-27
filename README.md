# ckksml-engine

Encrypted prediction engine for the machine learning models of [ckksml](https://ckksml.org), written in Rust. A client
encrypts its samples, a server computes the predictions of its model without decrypting them, and only the client can
read the result.

It is not a general homomorphic encryption library. Its operations are the ones that models are made of: a linear model
is one instruction, and in the other models a whole sum of products has the cost of a single product. The engine
receives the computation of a model as a whole and runs at the same time the operations that do not depend on one
another.

**Experimental.** The cryptography has had no external review. Do not use it to protect real data.

[`SPEC.md`](https://github.com/enkando/ckksml-engine/blob/main/SPEC.md) describes the design, the parameters and what is implemented.

## Use

The engine is a backend of [ckksml](https://github.com/enkando/ckksml), next to OpenFHE, SEAL and Lattigo. ckksml
trains and compiles the models, with the interface of scikit-learn; the engine does the encrypted computation when a
model asks for it by name. It runs every model of ckksml, except those that need
bootstrapping, which need the Lattigo backend. Several data owners can share a key.

It runs on Linux, Windows and macOS, on x86-64 and ARM processors, and uses AVX-512, AVX2 or NEON when the processor has
them. It needs Python 3.12 or newer:

```bash
pip install ckksml ckksml-engine
```

To build it from the source, install [Rust](https://rustup.rs) and run
`pip install git+https://github.com/enkando/ckksml-engine`.

```python
from ckksml import CKKSParams
from ckksml.sklearn import LogisticRegression
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)

model = LogisticRegression(ckks_params=CKKSParams(backend="ckksml-engine"))
model.fit(X, y).compile(X)

model.predict(X[:5], fhe="execute")     # encrypts, computes without decrypting, and decrypts the result
```

## In a web page

The package includes the client compiled to WebAssembly (360 KB): it creates the keys, encrypts and decrypts, with the
bytes of the Python client. `ckksml.web.save_web_client` writes what a page needs for a model. An installation from the
source needs `ci/build_web.sh` first.

## Benchmark

`benchmarks/models.py` times the same models on the engine and on the other backends of ckksml. The `benchmark` workflow
runs it on the machines of GitHub.

## License

BSD-3-Clause.
