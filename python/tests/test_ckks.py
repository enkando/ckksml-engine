"""The ciphertext operations, from Python."""

import signal
import threading
import time

import numpy as np
import pytest

from ckksml_engine import ckks

RINGS = [1 << k for k in range(12, 18)]


@pytest.fixture(scope="module")
def setup():
    context = ckks.Context(1 << 12, 3, 40, 60, 2, 50, None)
    secret = context.secret_key()
    return context, secret, context.evaluation_keys(secret, [1, 7])


def test_a_client_and_a_server_that_share_only_bytes(setup):
    context, secret, keys = setup
    x = np.random.default_rng(0).uniform(-1, 1, context.slots)
    server = ckks.Context(1 << 12, 3, 40, 60, 2, 50, None)
    received = server.load_ciphertext(context.encrypt(secret, x).to_bytes())
    server_keys = server.load_evaluation_keys(keys.to_bytes())
    square = server.sum_of_products(server_keys, [(received, received)])
    weights = server.encode(x, 2)
    result = server.weighted_sum([square, received], [0.5, -1.0], 2)
    result = server.add(result, server.weighted_sum([square], [weights], 2))
    result = server.rotate(server_keys, server.add_number(result, 3.0), 7)
    same_client = context.load_secret_key(secret.to_bytes())
    got = context.decrypt(same_client, context.load_ciphertext(result.to_bytes()))
    np.testing.assert_allclose(got, np.roll(x**2 / 2 - x + x**3 + 3, -7), atol=1e-6)
    assert result.level == 1 and server_keys.steps() == [(1, 3), (7, 3)]


def test_one_sum_of_products_and_weighted_terms(setup):
    context, secret, keys = setup
    x, y = np.random.default_rng(1).uniform(-1, 1, (2, context.slots))
    a, b = context.encrypt(secret, x), context.encrypt(secret, y)
    square = context.sum_of_products(keys, [(a, a)])
    result = context.sum(keys, [(square, b), (square, square)], [a, square], [0.5, context.encode(y, 2)], 2)
    np.testing.assert_allclose(context.decrypt(secret, result), 2 * x**2 * y + x**4 + x / 2, atol=1e-6)
    assert result.level == 1
    got = context.decrypt(secret, context.sub_plain(a, context.encode(y, 3)))
    np.testing.assert_allclose(got, x - y, atol=1e-6)
    with pytest.raises(ValueError, match="one weight for each term"):
        context.sum(keys, [(a, b)], [a], [], 3)


def test_new_ciphertexts_take_half_the_bytes(setup):
    context, secret, keys = setup
    new = context.encrypt(secret, np.ones(4))
    used = context.at_level(new, 2)
    assert len(new.to_bytes()) < 0.7 * len(used.to_bytes())
    assert abs(len(keys.to_bytes()) - 3 * context.key_bytes()) < 100


def test_errors(setup):
    context, secret, keys = setup
    x = context.encrypt(secret, np.ones(4))
    with pytest.raises(RuntimeError, match="no key to rotate by 2"):
        context.rotate(keys, x, 2)
    with pytest.raises(RuntimeError, match="deeper"):
        context.sum_of_products(keys, [(context.at_level(x, 0), x)])
    with pytest.raises(RuntimeError, match="another level"):
        context.add_plain(x, context.encode(np.ones(4), 1))
    with pytest.raises(ValueError, match="not finite"):
        context.encrypt(secret, np.array([np.nan]))
    with pytest.raises(ValueError, match="do not fit"):
        context.encrypt(secret, np.ones(context.slots + 1))
    with pytest.raises(ValueError, match="not a ciphertext"):
        context.load_ciphertext(x.to_bytes()[:-1])
    with pytest.raises(ValueError, match="at least one"):
        context.sum_of_products(keys, [])
    with pytest.raises(RuntimeError, match="not finite"):
        context.weighted_sum([x], [np.inf], 3)
    with pytest.raises(ValueError, match="impossible or not secure"):
        ckks.Context(1 << 12, 3, 60, 61, 2, 50, None)


def test_objects_of_other_parameters_are_refused(setup):
    context, secret, keys = setup
    other = ckks.Context(1 << 11, 3, 40, 60, 2, 50, None)
    x, mine = other.encrypt(other.secret_key(), np.ones(4)), context.encrypt(secret, np.ones(4))
    for operation in (
        lambda: context.decrypt(secret, x),
        lambda: context.add(mine, x),
        lambda: context.neg(x),
        lambda: context.weighted_sum([mine, x], [1.0, 1.0], 3),
        lambda: context.weighted_sum([mine], [other.encode(np.ones(4), 3)], 3),
        lambda: context.sum(keys, [(mine, x)], [], [], 3),
        lambda: other.rotate(keys, x, 1),
        lambda: other.encrypt(secret, np.ones(4)),
        lambda: other.evaluation_keys(secret, []),
    ):
        with pytest.raises(ValueError, match="other parameters"):
            operation()


def test_parameters_are_secure():
    with pytest.raises(ValueError, match="not secure enough"):
        ckks.Context(1 << 12, 3, 40, 60, 2, 50, 128)
    n, *special = ckks.choose(RINGS, 8, 40, 60, 128)
    assert ckks.Context(n, 8, 40, 60, *special, 128).modulus_bits <= {1 << 14: 430, 1 << 15: 868}[n]
    assert ckks.choose([1 << 12], 8, 40, 60, 128) is None
    assert ckks.choose([1 << 12], 8, 40, 60, None) is not None


def test_results_do_not_depend_on_the_threads(setup):
    context, secret, keys = setup
    x = context.encrypt(secret, np.ones(4))
    before = ckks.threads()
    results = []
    for count in (1, 3):
        ckks.set_threads(count)
        assert ckks.threads() == count
        results.append(context.sum_of_products(keys, [(x, x)]).to_bytes())
    ckks.set_threads(before)
    assert results[0] == results[1]


def test_parties_share_a_key(setup):
    context, _, _ = setup
    session, steps = bytes(range(32)), [1, 7]
    parties, first = zip(*(ckks.Party.new(context, session, steps) for _ in range(3)), strict=True)
    server, answer = ckks.Coordinator.new(context, session, steps, list(first))
    keys = server.finish(context, [p.answer(context, answer) for p in parties])
    x = np.random.default_rng(3).uniform(-1, 1, (3, context.slots))
    a, b, c = (p.encrypt(context, v) for p, v in zip(parties, x, strict=True))
    total = context.add(context.add(a, b), c)
    result = context.rotate(keys, context.sum_of_products(keys, [(total, total)]), 7)
    shares = [p.share(context, result, 1, 20.0) for p in parties]
    moved = context.load_ciphertext(ckks.combine_shares(context, result, shares).to_bytes())
    expected = np.roll(x.sum(0) ** 2, -7)
    np.testing.assert_allclose(parties[1].decrypt(context, moved), expected, atol=1e-3)
    assert np.abs(parties[0].decrypt(context, moved) - expected).max() > 1
    with pytest.raises(RuntimeError, match="out of order"):
        server.finish(context, [])
    with pytest.raises(ValueError, match="no party 3"):
        parties[0].share(context, result, 3, 20.0)
    with pytest.raises(ValueError, match="malformed"):
        ckks.combine_shares(context, result, [shares[0][:-1]])


def test_a_program_has_the_same_bits_as_its_operations(setup):
    context, secret, keys = setup
    x, y = np.random.default_rng(4).uniform(-1, 1, (2, context.slots))
    a, b = context.encrypt(secret, x), context.encrypt(secret, y)
    w, v = context.encode(y, 3), context.encode(x, 2)
    product = context.sum(keys, [(a, b), (a, a)], [b, a], [0.5, w], 3)
    turned = context.rotate(keys, product, 7)
    last = context.sub_plain(context.neg(context.add_number(context.add(turned, product), 0.5)), v)
    last = context.sub(context.add_plain(last, v), context.weighted_sum([a], [2.0], 3))

    program = ckks.Program(context)
    p = program.sum([(a, b), (a, a)], [b, a], [0.5, w], 3)
    t = program.rotate(p, 7)
    q = program.sub_plain(program.neg(program.add_number(program.add(t, p), 0.5)), v)
    q = program.sub(program.add_plain(q, v), program.sum([], [a], [2.0], 3))
    assert (p.level, q.level) == (2, 2) and len(program) == 11  # two ciphertexts and nine operations
    results = program.run(keys, [q, t, a])
    assert [r.to_bytes() for r in results] == [last.to_bytes(), turned.to_bytes(), a.to_bytes()]


def test_what_a_program_refuses(setup):
    context, secret, keys = setup
    program, other = ckks.Program(context), ckks.Program(context)
    a = context.encrypt(secret, np.ones(4))
    with pytest.raises(ValueError, match="another program"):
        program.neg(other.neg(a))
    with pytest.raises(RuntimeError, match="deeper"):
        program.sum([(a, a)], [], [], 0)
    with pytest.raises(RuntimeError, match="another level"):
        program.add_plain(a, context.encode(np.ones(4), 1))
    with pytest.raises(ValueError, match="one weight for each term"):
        program.sum([(a, a)], [a], [], 3)
    with pytest.raises(RuntimeError, match="no key to rotate by 2"):
        program.run(keys, [program.rotate(a, 2)])
    small = ckks.Context(1 << 11, 3, 40, 60, 2, 50, None)
    with pytest.raises(ValueError, match="other parameters"):
        program.neg(small.encrypt(small.secret_key(), np.ones(4)))


def test_a_program_stops_when_the_user_interrupts_it(setup):
    context, secret, keys = setup
    program = ckks.Program(context)
    x = context.encrypt(secret, np.ones(4))
    for _ in range(100_000):  # minutes of work
        x = program.rotate(x, 1)
    threading.Timer(0.5, signal.raise_signal, [signal.SIGINT]).start()
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        program.run(keys, [x])
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("period, count", [(1, 5), (64, 32), (64, 45), (2048, 2)])
def test_many_short_vectors_in_one_ciphertext(setup, period, count):
    context, secret, _ = setup
    rows = np.random.default_rng(2).uniform(-1, 1, (count, period))
    keys = context.evaluation_keys(secret, context.unpacking_steps(period, count))
    packed = context.encrypt_packed(secret, rows)
    assert len(packed) == -(-count * period // context.slots)
    received = [context.load_ciphertext(x.to_bytes()) for x in packed]
    separated = context.unpack(keys, received, period, count)
    assert len(separated) == count and all(x.level == 3 for x in separated)
    for row, x in zip(rows, separated, strict=True):
        np.testing.assert_allclose(context.decrypt(secret, x), np.tile(row, context.slots // period), atol=1e-6)
    some = context.unpack(keys, received, period, count, [j % 3 == 1 for j in range(count)])
    assert [x is not None for x in some] == [j % 3 == 1 for j in range(count)]
    np.testing.assert_allclose(context.decrypt(secret, some[1])[:period], rows[1], atol=1e-6)
    with pytest.raises(ValueError, match="one value for each row"):
        context.unpack(keys, received, period, count, [True] * (count + 1))


def test_vectors_that_cannot_be_packed(setup):
    context, secret, keys = setup
    for shape in [(2, 3), (1, 4096), (0, 4), (2, 0)]:
        with pytest.raises(ValueError, match="cannot repeat"):
            context.encrypt_packed(secret, np.zeros(shape))
    with pytest.raises(ValueError, match="too large or not finite"):
        context.encrypt_packed(secret, np.full((1, 4), np.nan))
    packed = context.encrypt_packed(secret, np.zeros((2, 4)))
    with pytest.raises(RuntimeError, match="no key to rotate"):
        context.unpack(keys, packed, 4, 2)
    for period, count in [(4, 0), (3, 2), (4, 1000)]:
        with pytest.raises(RuntimeError, match="number of vectors"):
            context.unpack(keys, packed, period, count)


def test_a_rotation_at_a_lower_level_has_a_smaller_key():
    context = ckks.Context(4096, 3, 40, 60, 2, 50, None)
    secret = context.secret_key()
    keys = context.evaluation_keys(secret, [(5, 1), 7, (7, 0)])
    assert keys.steps() == [(5, 1), (7, 3)]
    assert context.key_bytes(1) < context.key_bytes(3) == context.key_bytes()
    x = np.linspace(-1, 1, context.slots)
    fresh = context.encrypt(secret, x)
    square = context.sum_of_products(keys, [(fresh, fresh)])
    fourth = context.sum_of_products(keys, [(square, square)])
    np.testing.assert_allclose(context.decrypt(secret, context.rotate(keys, fourth, 5)), np.roll(x**4, -5), atol=1e-6)
    with pytest.raises(RuntimeError, match="at this level"):
        context.rotate(keys, square, 5)
