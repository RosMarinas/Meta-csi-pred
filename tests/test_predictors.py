import numpy as np
import torch

from src.models.baselines import PersistenceBaseline
from src.models.predictors import GRUPredictor
from src.training.checkpoints import load_checkpoint, save_checkpoint
from src.training.seed import set_seed
from src.training.supervised import evaluate_model, train_supervised


def test_persistence_baseline_returns_last_frame():
    X = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3)

    predictions = PersistenceBaseline()(X)

    assert predictions.shape == (2, 3)
    assert torch.equal(predictions, X[:, -1, :])


def test_gru_predictor_forward_returns_batch_by_subcarrier_shape():
    model = GRUPredictor(input_size=5, hidden_size=8)
    X = torch.randn(4, 6, 5)

    predictions = model(X)

    assert predictions.shape == (4, 5)


def test_supervised_training_reduces_loss_on_simple_numpy_mapping():
    set_seed(7)
    X = np.random.randn(80, 3, 2).astype(np.float32)
    y = (0.5 * X[:, -1, :] - 0.25 * X[:, 0, :]).astype(np.float32)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(6, 2))

    history = train_supervised(
        model,
        X,
        y,
        num_epochs=30,
        batch_size=16,
        learning_rate=0.05,
        seed=7,
    )
    predictions, loss = evaluate_model(model, X, y)

    assert len(history) == 30
    assert history[-1] < history[0]
    assert predictions.shape == y.shape
    assert torch.isfinite(torch.tensor(loss))


def test_checkpoint_round_trip_restores_model_outputs(tmp_path):
    set_seed(3)
    model = GRUPredictor(input_size=3, hidden_size=4)
    X = torch.randn(2, 5, 3)
    expected_shape = model(X).shape
    checkpoint_path = tmp_path / "model.pt"

    payload = save_checkpoint(
        checkpoint_path,
        model,
        config={"model": "gru"},
        extra={"epoch": 2},
    )
    restored = GRUPredictor(input_size=3, hidden_size=4)
    loaded_payload = load_checkpoint(checkpoint_path, restored)

    assert payload["config"] == {"model": "gru"}
    assert loaded_payload["extra"] == {"epoch": 2}
    assert restored(X).shape == expected_shape
