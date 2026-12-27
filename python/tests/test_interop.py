"""Ciphertexts of the engine read by other libraries, and the reverse, with the programs in ``interop``."""

import os
import subprocess

import numpy as np
import pytest

from ckksml_engine import LinearClient, LinearPlan, ckks

PROGRAMS = {name: os.environ.get(f"CKKSML_ENGINE_{name.upper()}") for name in ("lattigo", "openfhe")}


def run(library, *args, samples=None):
    if not PROGRAMS[library]:
        pytest.skip(f"CKKSML_ENGINE_{library.upper()} does not name the program")
    text = None if samples is None else "\n".join(" ".join(map(repr, map(float, x))) for x in samples)
    out = subprocess.run(
        [PROGRAMS[library], *map(str, args)], input=text, capture_output=True, text=True, check=True, timeout=60
    )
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
    np.testing.assert_allclose(run("lattigo", "inputs", key, request), x, rtol=0, atol=precision)
    response.write_bytes(server.run(request.read_bytes()))
    np.testing.assert_allclose(run("lattigo", "scores", key, response), scores, rtol=0, atol=plan.error)

    run("lattigo", "encrypt", key, request, samples=x)
    answer = LinearClient.from_bytes(key.read_bytes()).decrypt(server.run(request.read_bytes()))
    np.testing.assert_allclose(answer, scores, rtol=0, atol=plan.error)


@pytest.mark.parametrize("library", ["lattigo", "openfhe"])
# one and two base primes, one and several special primes, scales up to the largest
@pytest.mark.parametrize(
    ("n", "depth", "scale", "base"), [(1 << 13, 1, 40, 50), (1 << 14, 4, 45, 60), (1 << 15, 7, 50, 70)]
)
def test_encrypted_vectors_mean_the_same_to_other_libraries(tmp_path, library, n, depth, scale, base):
    rng = np.random.default_rng(n)
    _, special, special_bits = ckks.choose([n], depth, scale, base, 128)
    shape = (n, depth, scale, base, special, special_bits)
    context = ckks.Context(*shape, security=128)
    secret = context.secret_key()
    keys = context.evaluation_keys(secret, [1, 5])
    x, y = rng.uniform(-0.5, 0.5, (2, context.slots))
    key, file = tmp_path / "secret", tmp_path / "ciphertext"
    key.write_bytes(secret.to_bytes())
    where = (",".join(map(str, shape)), key, file)
    atol = 2.0 ** (18 - scale)

    def read(ciphertext):
        file.write_bytes(ciphertext.to_bytes())
        return run(library, "slots", *where).ravel()

    # what the engine encrypts and computes, read by the library
    a = context.encrypt(secret, x)
    np.testing.assert_allclose(read(a), x, rtol=0, atol=atol)
    np.testing.assert_allclose(read(context.rotate(keys, a, 5)), np.roll(x, -5), rtol=0, atol=atol)

    # what the library encrypts, read and computed on by the engine
    run(library, "vector", *where, samples=y[:, None])
    b = context.load_ciphertext(file.read_bytes())
    np.testing.assert_allclose(context.decrypt(secret, b), y, rtol=0, atol=atol)
    vector = context.encode(x, depth)
    total = context.sum(keys, [(a, b), (b, b)], [a, b], [0.5, vector], depth)
    expected = x * y + y * y + 0.5 * x + x * y
    np.testing.assert_allclose(read(total), expected, rtol=0, atol=atol)
    for _ in range(depth - 1):
        total, expected = context.sum_of_products(keys, [(total, total)]), expected * expected
        total, expected = context.rotate(keys, total, 1), np.roll(expected, -1)
    assert total.level == 0
    np.testing.assert_allclose(read(total), expected, rtol=0, atol=8 * atol)
