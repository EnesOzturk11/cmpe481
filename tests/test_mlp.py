import numpy as np
import pandas as pd

from src import core, mlp

PARAMS = {"hidden_layer_sizes": (8,), "alpha": 1e-4, "learning_rate_init": 0.05}  # one batch per epoch here


def frame():
    """12 matches of 20 rounds; the label follows the first column, the other two are noise."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 3))
    return pd.DataFrame(X, columns=list("abc")).assign(match_id=np.repeat(np.arange(12), 20),
                                                       round_winner=np.where(X[:, 0] > 0, "CT", "T"))


def test_epoch_curves():
    d = frame()
    folds = core.cv_folds(d)
    cur = mlp.epoch_curves(d[list("abc")], d.round_winner, folds, PARAMS, 30, core.SEED)
    assert len(cur) == 5 * 30 and np.isfinite(cur.to_numpy()).all()
    first, last = cur[cur.epoch == 1], cur[cur.epoch == 30]
    assert (last.train_loss.to_numpy() < first.train_loss.to_numpy()).all()
    assert last.val_acc.mean() > 0.9
    pd.testing.assert_frame_equal(cur, mlp.epoch_curves(d[list("abc")], d.round_winner, folds, PARAMS, 30, core.SEED))


def test_torch_net_layers_and_curves():
    import torch
    kinds = lambda net: [type(m).__name__ for m in net]
    assert kinds(mlp.torch_net(3, (8, 4), False, 0.0)) == ["Linear", "ReLU", "Linear", "ReLU", "Linear"]
    assert kinds(mlp.torch_net(3, (8,), True, 0.3)) == ["Linear", "BatchNorm1d", "ReLU", "Dropout", "Linear"]
    torch.set_num_threads(1)
    d = frame()
    args = (d[list("abc")], d.round_winner, core.cv_folds(d), (8,), True, 0.3, 40, core.SEED)
    cur = mlp.torch_curves(*args)
    assert len(cur) == 5 * 40 and np.isfinite(cur.to_numpy()).all()
    assert cur[cur.epoch == 40].train_loss.mean() < cur[cur.epoch == 1].train_loss.mean()
    pd.testing.assert_frame_equal(cur, mlp.torch_curves(*args))


def test_variants_start_with_the_chosen_network():
    on = pd.DataFrame({"params": [{"alpha": 1, "max_iter": 50}]}, index=["MLP"])
    v = mlp.variants(on)
    assert next(iter(v.values())) == ("MLP", {}) and len(set(v)) == len(v)
