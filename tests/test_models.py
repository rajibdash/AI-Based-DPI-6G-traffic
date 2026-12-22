# Author: Rajib Dash
import numpy as np
import pytest
import torch

from dpi6g.config import FederatedConfig, TrainConfig, load_config
from dpi6g.data import CLASSES
from dpi6g.evaluation import binary_metrics, calibrate_threshold
from dpi6g.explain import explain_flow, permutation_importance
from dpi6g.models import NETWORKS, AnomalyDetector, RandomForestIDS, RLPolicy, SignatureDPI, build_network
from dpi6g.models.rl import ACTIONS, reward
from dpi6g.training import (dirichlet_split, federated_train, load_model, malicious_score, save_model)


@pytest.mark.parametrize("name", list(NETWORKS))
def test_networks_give_finite_logits_and_every_weight_gets_a_gradient(name, data):
    model = build_network(name).eval()
    out = model(torch.from_numpy(data.seq[:8]), torch.from_numpy(data.stats[:8]))
    assert out.shape == (8, len(CLASSES)) and torch.isfinite(out).all()
    out.square().sum().backward()
    assert all(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("name", ["lstm", "transformer"])
def test_padding_does_not_change_the_output(name, data):
    model = build_network(name).eval()
    i = int(np.argmin(data.seq[..., -1].sum(1)))       # shortest flow
    seq = torch.from_numpy(data.seq[i:i + 1].copy())
    n = int(seq[0, :, -1].sum())
    noisy = seq.clone()
    noisy[0, n:, :-1] = 5.0
    stats = torch.from_numpy(data.stats[i:i + 1])
    assert n < seq.shape[1]
    torch.testing.assert_close(model(seq, stats), model(noisy, stats))


def test_detectors_beat_chance(train, test, dnn):
    from sklearn.metrics import roc_auc_score
    scores = {
        "dnn": malicious_score(dnn, test),
        "forest": RandomForestIDS(trees=30).fit(train).score(test),
        "autoencoder": AnomalyDetector(epochs=15).fit(train).score(test),
        "gan": AnomalyDetector("gan", epochs=15).fit(train).score(test),
        "rl": RLPolicy(epochs=20, batch_size=64).fit(train).score(test),
        "signature": SignatureDPI().score(test),
    }
    for name, s in scores.items():
        assert roc_auc_score(test.malicious, s) > .6, name


def test_rl_reward_prefers_the_right_action():
    actions, load = torch.arange(3), torch.zeros(3)
    assert ACTIONS[reward(torch.zeros(3, dtype=bool), actions, load).argmax()] == "allow"
    assert ACTIONS[reward(torch.ones(3, dtype=bool), actions, load).argmax()] == "drop"


def test_metrics_and_threshold():
    m = binary_metrics([1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
    assert m["accuracy"] == pytest.approx(.6)
    assert (m["fpr"], m["fnr"]) == (pytest.approx(1 / 3), .5)
    scores = np.linspace(0, 1, 1001)
    assert (scores > calibrate_threshold(scores, .02)).mean() == pytest.approx(.02, abs=.002)


def test_dirichlet_split_is_a_partition():
    y = np.random.default_rng(0).integers(0, 5, 400)
    parts = dirichlet_split(y, 4, .5)
    assert sorted(np.concatenate(parts)) == list(range(400))


def test_federated_training_runs_every_round(train, test):
    seen = []
    model = federated_train("dnn", train, FederatedConfig(clients=3, rounds=2), TrainConfig(batch_size=64),
                            on_round=lambda r, m: seen.append(r))
    assert seen == [1, 2]
    np.testing.assert_allclose(model.mean.numpy(), train.stats.mean(0), rtol=1e-3, atol=1e-3)
    assert np.isfinite(malicious_score(model, test)).all()


def test_checkpoint_round_trip(tmp_path, dnn, test):
    save_model(tmp_path / "m.pt", "dnn", dnn, .4)
    model, threshold = load_model(tmp_path / "m.pt")
    assert threshold == .4
    np.testing.assert_allclose(malicious_score(model, test), malicious_score(dnn, test))


def test_explanations(dnn, test):
    imp = permutation_importance(lambda d: malicious_score(dnn, d), test, repeats=1)
    assert max(imp.values()) > 0
    i = int(malicious_score(dnn, test).argmax())
    reasons = explain_flow(dnn, test.seq[i], test.stats[i])
    assert 0 < len(reasons) <= 3 and all(v > 0 for _, v in reasons)


def test_config_rejects_unknown_keys(tmp_path):
    (tmp_path / "c.yaml").write_text("train: {epoch: 3}")
    with pytest.raises(TypeError):
        load_config(tmp_path / "c.yaml")
