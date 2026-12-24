"""Unit tests for Stage 1B Level 2A/2B neural routers."""

from __future__ import annotations

import numpy as np

from src.router.neural_routers import (
    MLPGate,
    PrototypeCosineRouter,
    count_module_params,
    predict_mlp_with_abstention,
    train_mlp_gate,
)


def test_mlp_gate_train_and_abstention() -> None:
    rng = np.random.default_rng(42)
    centers = np.eye(4, 16, dtype=np.float32)
    xs, ys = [], []
    for k in range(4):
        pts = centers[k] + rng.normal(0.0, 0.05, size=(30, 16)).astype(np.float32)
        xs.append(pts)
        ys.append(np.full(30, k, dtype=int))
    x_train = np.concatenate(xs, axis=0)
    y_train = np.concatenate(ys, axis=0)

    gate = train_mlp_gate(x_train, y_train, hidden_dim=32, epochs=25, lr=5e-3, batch_size=32, seed=42)
    assert isinstance(gate, MLPGate)
    assert count_module_params(gate) > 0

    preds, probs = predict_mlp_with_abstention(gate, x_train, tau_prob=0.0)
    assert float(np.mean(preds == y_train)) >= 0.98
    assert float(np.mean(probs)) > 0.8

    # High confidence threshold should abstain uncertain noise vector to k=0
    noisy = np.zeros((1, 16), dtype=np.float32)
    n_preds, _ = predict_mlp_with_abstention(gate, noisy, tau_prob=0.99)
    assert int(n_preds[0]) == 0


def test_prototype_cosine_router_rejects_ood() -> None:
    # 3 orthogonal in-domain skills (classes 1, 2, 3) + 1 orthogonal OOD vector (class 0)
    e0 = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    e1 = np.array([[0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    e2 = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)
    e3 = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)

    x_train = np.repeat(np.concatenate([e0, e1, e2, e3], axis=0), 5, axis=0)
    y_train = np.repeat(np.array([0, 1, 2, 3], dtype=int), 5)

    router = PrototypeCosineRouter().fit(x_train, y_train)
    preds, sims = router.predict(np.concatenate([e0, e1, e2, e3], axis=0))
    assert list(preds) == [0, 1, 2, 3]
    assert float(sims[0]) < router.gamma
    assert float(sims[1]) >= router.gamma
