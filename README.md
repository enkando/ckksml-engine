# ckksml-engine

Encrypted prediction engine for machine learning models, written in Rust. A client encrypts its samples, a server
computes the predictions of its model without decrypting them, and only the client can read the result.

It is not a general homomorphic encryption library. It receives a whole model, plans the computation, and runs
instructions made for models: matrix products, distances, tree comparisons and activations.

**Experimental.** The cryptography has had no external review. Do not use it to protect real data.

`SPEC.md` describes the design, the parameters and what is implemented.

## Example

There are no published packages yet. With Python 3.12 or newer and [Rust](https://rustup.rs) installed:

```bash
pip install git+https://github.com/kanokobo/ckksml-engine
```

```python
import numpy as np
from ckksml_engine import LinearPlan
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

X, y = load_breast_cancer(return_X_y=True)
X = StandardScaler().fit_transform(X)
model = LogisticRegression().fit(X, y)

plan = LinearPlan(model.coef_, model.intercept_, X.min(axis=0), X.max(axis=0), precision=1e-6)
client, server = plan.client(), plan.server()

request = client.encrypt(X[:5])       # on the client
response = server.run(request)        # on the server, which has no key
scores = client.decrypt(response)     # on the client

assert np.allclose(scores[:, 0], model.decision_function(X[:5]), atol=1e-6)
```

## License

BSD-3-Clause.
