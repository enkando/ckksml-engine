import numpy as np
import pytest

from ckksml_engine import LinearClient, LinearPlan, LinearServer


@pytest.fixture
def model():
    rng = np.random.default_rng(0)
    return rng.normal(size=(3, 8)), rng.normal(size=3), np.full(8, -2.0), np.full(8, 3.0)


@pytest.mark.parametrize("n_samples", [1, 100, 3000])
@pytest.mark.parametrize("precision", [1e-2, 1e-6])
def test_scores_match_the_model(model, n_samples, precision):
    weights, intercepts, lower, upper = model
    plan = LinearPlan(*model, precision=precision)
    X = np.random.default_rng(1).uniform(-2, 3, size=(n_samples, 8))
    client = plan.client()
    scores = client.decrypt(plan.server().run(client.encrypt(X)))
    assert scores.shape == (n_samples, 3)
    assert plan.error <= precision
    np.testing.assert_allclose(scores, X @ weights.T + intercepts, rtol=0, atol=plan.error)


def test_client_and_server_work_from_stored_bytes(model):
    plan = LinearPlan(*model)
    client = LinearClient.from_spec(plan.spec())
    server = LinearServer.from_bytes(plan.server().to_bytes())
    X = np.zeros((2, 8))
    response = server.run(client.encrypt(X))
    again = LinearClient.from_bytes(client.to_bytes())
    np.testing.assert_array_equal(again.decrypt(response), client.decrypt(response))


def test_other_memory_layouts_are_accepted(model):
    plan = LinearPlan(*model)
    client, server = plan.client(), plan.server()
    X = np.random.default_rng(2).uniform(-1, 1, size=(5, 16))
    expected = client.decrypt(server.run(client.encrypt(X[:, ::2].copy())))
    for view in (X[:, ::2], np.asfortranarray(X[:, ::2])):
        np.testing.assert_allclose(client.decrypt(server.run(client.encrypt(view))), expected, atol=2e-6)


def test_invalid_data_raises_value_error(model):
    plan = LinearPlan(*model)
    client, server = plan.client(), plan.server()
    request = client.encrypt(np.zeros((1, 8)))
    with pytest.raises(ValueError, match="one value for each feature"):
        client.encrypt(np.zeros((1, 7)))
    with pytest.raises(ValueError, match="finite"):
        client.encrypt(np.full((1, 8), np.nan))
    with pytest.raises(ValueError, match="damaged"):
        server.run(request[:-1])
    with pytest.raises(ValueError, match="another model"):
        LinearPlan(*model).server().run(request)
    with pytest.raises(ValueError, match="security"):
        LinearPlan(*model, security=80)
    with pytest.raises(ValueError, match="precision"):
        LinearPlan(*model, precision=1e-40)
