"""Ciphertexts of the engine read by Lattigo, and the reverse, with the program in ``interop/lattigo``."""

import os
import subprocess

import numpy as np
import pytest

from ckksml_engine import LinearClient, LinearPlan

PROGRAM = os.environ.get("CKKSML_ENGINE_LATTIGO")
pytestmark = pytest.mark.skipif(not PROGRAM, reason="CKKSML_ENGINE_LATTIGO does not name the program")


def run(*args, samples=None):
    text = None if samples is None else "\n".join(" ".join(map(repr, map(float, x))) for x in samples)
    out = subprocess.run([PROGRAM, *map(str, args)], input=text, capture_output=True, text=True, check=True, timeout=60)
    return np.array([[float(v) for v in line.split()] for line in out.stdout.splitlines()])


# both layouts, one and several groups of samples, one and two primes
@pytest.mark.parametrize(
    ("samples", "features", "outputs", "precision"),
    [(1, 30, 1, 1e-9), (20, 30, 3, 1e-9), (700, 7, 2, 1e-9), (4500, 3, 2, 1e-9), (5, 10, 2, 1e-3), (2500, 2, 1, 1e-3)],
)
def test_ciphertexts_mean_the_same_to_lattigo(tmp_path, samples, features, outputs, precision):
    rng = np.random.default_rng(samples)
    weights, intercepts = rng.normal(size=(outputs, features)), rng.normal(size=outputs)
    lower, upper = -rng.uniform(1, 3, features), rng.uniform(1, 3, features)
    x = rng.uniform(lower, upper, (samples, features))
    scores = x @ weights.T + intercepts
    plan = LinearPlan(weights, intercepts, lower, upper, precision=precision)
    client, server = plan.client(), plan.server()
    key, request, response = tmp_path / "client", tmp_path / "request", tmp_path / "response"
    key.write_bytes(client.to_bytes())

    request.write_bytes(client.encrypt(x))
    np.testing.assert_allclose(run("inputs", key, request), x, rtol=0, atol=precision)
    response.write_bytes(server.run(request.read_bytes()))
    np.testing.assert_allclose(run("scores", key, response), scores, rtol=0, atol=plan.error)

    run("encrypt", key, request, samples=x)
    answer = LinearClient.from_bytes(key.read_bytes()).decrypt(server.run(request.read_bytes()))
    np.testing.assert_allclose(answer, scores, rtol=0, atol=plan.error)
