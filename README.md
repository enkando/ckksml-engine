# ckksml-engine

Encrypted prediction engine for the machine learning models of [ckksml](https://ckksml.org), written in Rust. A client
encrypts its samples, a server computes the predictions of its model without decrypting them, and only the client can
read the result.

It is not a general homomorphic encryption library. It receives a whole model, plans the computation, and runs
instructions made for models: matrix products, distances, tree comparisons and activations.

**Experimental.** The cryptography has had no external review. Do not use it to protect real data.

`SPEC.md` describes the design, the parameters and what is implemented.

## Use

The engine is a backend of [ckksml](https://github.com/kanokobo/ckksml), next to OpenFHE, SEAL and Lattigo. ckksml
trains and compiles the models, with the interface of scikit-learn; the engine does the encrypted computation when a
model asks for it by name. It runs linear models so far.

There are no published packages yet. With Python 3.12 or newer and [Rust](https://rustup.rs) installed:

```bash
pip install git+https://github.com/kanokobo/ckksml-engine
pip install git+https://github.com/kanokobo/ckksml@engine
```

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

## License

BSD-3-Clause.
