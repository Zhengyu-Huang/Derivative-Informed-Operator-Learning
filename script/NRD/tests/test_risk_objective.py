"""Standard MAP numerics and read-only compatibility with historical risk files."""
import numpy as np
import pytest
import torch

from script.NRD import optimize_risk as optimization


class Prior:
    dimension, shape = 4, (2, 2)
    B = np.array([[1., .1, 0., 0.], [.2, .8, 0., 0.], [0., .1, .6, 0.], [0., 0., .1, .9]])

    def decode(self, xi):
        return (self.B @ xi).reshape(self.shape)

    def pullback(self, gradient):
        return self.B.T @ np.asarray(gradient).reshape(-1)


class Model(torch.nn.Module):
    def __init__(self, coefficient):
        super().__init__()
        self.register_buffer("coefficient", torch.tensor(coefficient, dtype=torch.float64))

    def forward(self, field):
        return self.coefficient * (torch.sin(field) + .1 * field.square())


H = np.array([[.2, .1, .3, .4], [.5, 0., .3, .2]])
Y, SIGMA = np.array([.2, -.4]), .3
X, V = np.array([.1, -.2, .05, .3]), np.array([.3, .2, -.1, .4])


def test_standard_MAP_value_gradient_and_exact_HVP_match_direct_autograd():
    models = [Model(c) for c in (.2, .7, 1.1, 1.5, 2.)]
    objective = optimization.SurrogateMAPObjective(models, Prior(), H, Y, SIGMA)
    b, h, y = torch.tensor(Prior.B), torch.tensor(H), torch.tensor(Y)

    def scalar(x):
        state = torch.stack([model((b @ x).reshape(1, 2, 2)) for model in models]).mean(0)
        residual = h @ state.reshape(-1) - y
        return .5 * residual.square().sum() / SIGMA**2 + .5 * x.square().sum()

    x = torch.tensor(X, requires_grad=True)
    expected = scalar(x)
    gradient = torch.autograd.grad(expected, x)[0].numpy()
    hessian = torch.autograd.functional.hessian(scalar, x).numpy()
    actual, actual_gradient = objective.value_and_grad(X)
    assert actual == pytest.approx(expected.item(), rel=1e-13)
    np.testing.assert_allclose(actual_gradient, gradient, rtol=2e-12, atol=2e-12)
    product = objective.linearize_hessian(X)
    np.testing.assert_allclose(product(V), hessian @ V, rtol=3e-12, atol=3e-12)
    step = 1e-5
    difference = (objective.value_and_grad(X + step*V)[1] - objective.value_and_grad(X - step*V)[1]) / (2*step)
    np.testing.assert_allclose(product(V), difference, rtol=2e-8, atol=2e-9)
    assert not hasattr(objective, "risk") and not hasattr(objective, "_risk_value_and_grad")


def test_old_risk_endpoint_is_read_only_and_retains_its_full_historical_objective(tmp_path, monkeypatch):
    # Construct a historical record from arrays, without an active risk objective.
    field = Prior().decode(X)
    member_states = np.array([c * (np.sin(field) + .1 * field**2) for c in (.2, .7, 1.1, 1.5, 2.)])
    state = member_states.mean(0)
    member_predictions = member_states.reshape(5, -1) @ H.T
    prediction, residual = H @ state.ravel(), H @ state.ravel() - Y
    misfits = .5 * np.square(member_predictions - Y).sum(axis=1) / SIGMA**2
    spread = np.std(misfits, ddof=1)
    misfit, prior = .5 * float(residual @ residual) / SIGMA**2, .5 * float(X @ X)
    archive = tmp_path / "starts/start_00.npz"
    optimization.atomic_write_npz(archive, xi=X, initial_xi=X, log_diffusivity=field,
        surrogate_state=state, predicted_observations=prediction, observation_residual=residual,
        gradient_xi=np.ones(4), member_predicted_observations=member_predictions)
    record = {"id": 0, "protocol_hash": "old-protocol", "status": "not_converged",
              "file": "starts/start_00.npz", "sha256": optimization.file_sha256(archive),
              "risk": 3, "member_misfits": misfits.tolist(), "member_misfit_std": spread,
              "risk_penalty": 3 * spread, "map_objective": misfit + prior,
              "objective": misfit + prior + 3 * spread, "misfit": misfit, "prior": prior,
              "gradient_inf": 1., "optimizer_success": False, "strictly_converged": False}
    optimization.atomic_write_json(tmp_path / "starts/start_00.json", record)
    before = {path: (optimization.file_sha256(path), path.stat().st_mtime_ns)
              for path in tmp_path.rglob("*") if path.is_file()}
    settings = {"risk": 3, "strict_gradient_inf_threshold": 1e-5}
    with monkeypatch.context() as guard:
        for name in ("_load_models", "make_solver", "minimize_newton_cg", "atomic_write_json"):
            guard.setattr(optimization, name, lambda *a, **k: pytest.fail("Historical reading must not compute or write"))
        actual = optimization._read_start(tmp_path, 0, "old-protocol", X, Prior(), H,
                                          {"observations": Y, "noise_std": np.array(SIGMA)}, settings)
    assert actual == record and actual["objective"] > actual["map_objective"]
    assert before == {path: (optimization.file_sha256(path), path.stat().st_mtime_ns)
                      for path in tmp_path.rglob("*") if path.is_file()}
    record["risk_penalty"] += 1
    optimization.atomic_write_json(tmp_path / "starts/start_00.json", record)
    with pytest.raises(ValueError, match="risk_penalty"):
        optimization._read_start(tmp_path, 0, "old-protocol", X, Prior(), H,
                                 {"observations": Y, "noise_std": np.array(SIGMA)}, settings)


def test_standard_search_and_verify_refuse_old_risk3_before_any_PDE_setup(tmp_path, monkeypatch):
    protocol = {"risk": 3, "optimization_settings": {"risk": 3}}
    root = tmp_path / "old-risk"
    optimization.atomic_write_json(root / "protocol.json", {"protocol": protocol, "protocol_hash": optimization.canonical_hash(protocol)})
    monkeypatch.setattr(optimization, "_reference", lambda *a: pytest.fail("Historical risk must fail before PDE setup"))
    with pytest.raises(ValueError, match="risk-3 results are read-only"):
        optimization.search(tmp_path / "data", root)
    monkeypatch.setattr(optimization, "_read_freeze", lambda _: (protocol, {}, "hash"))
    with pytest.raises(ValueError, match="risk-3 results are read-only"):
        optimization.verify(root)
    with pytest.raises(ValueError, match="risk-3 results are read-only"):
        optimization._save_start(tmp_path / "new", 0, None, X, {"risk": 3}, "hash")
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("value", [0, 3])
def test_active_APIs_no_longer_accept_a_risk_parameter(tmp_path, value):
    for function, arguments in (
        (optimization.search, (tmp_path,)), (optimization.verify, (tmp_path,)),
        (optimization._surrogate_settings, (300, 1e-6)),
        (optimization._default_output, (tmp_path, [1])),
        (optimization.SurrogateMAPObjective, ([Model(1.)], Prior(), H, Y, SIGMA)),
    ):
        with pytest.raises(TypeError, match="risk"):
            function(*arguments, risk=value)


def test_historical_risk_identity_and_stable_spread_are_preserved():
    assert optimization._protocol_risk({}) == 0
    assert optimization._protocol_risk({"risk": 0}) == 0
    assert optimization._protocol_risk({"risk": 3, "optimization_settings": {"risk": 3}}) == 3
    with pytest.raises(ValueError, match="inconsistent"):
        optimization._protocol_risk({"risk": 3})
    for bad in (-1, 1, 3., True, np.nan):
        with pytest.raises(ValueError, match="risk must"):
            optimization._protocol_risk({"risk": bad})
    spread, _ = optimization._member_misfit_spread(np.full(5, 123.456))
    assert spread == 0
