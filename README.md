# ckksml-engine

Encrypted prediction engine for machine learning models, written in Rust. A client encrypts its samples, a server
computes the predictions of its model without decrypting them, and only the client can read the result.

It is not a general homomorphic encryption library. It receives a whole model, plans the computation, and runs
instructions made for models: matrix products, distances, tree comparisons and activations.

**Experimental.** The cryptography has had no external review. Do not use it to protect real data.

`SPEC.md` describes the design, the parameters and what is implemented.

## License

BSD-3-Clause.
