"""Repayment sequences and the PyTorch model."""

import numpy as np
import pandas as pd
import pytest

from credit_risk.sequences import CHANNELS, build_sequences, sequence_aggregates

CH = {c: i for i, c in enumerate(CHANNELS)}


@pytest.fixture
def seqs(tiny_tables):
    pos = pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1, 9],
            "MONTHS_BALANCE": [-1, -1, -13, -1],  # -13 is outside a 12-month window; applicant 9 is not in the sample
            "CNT_INSTALMENT_FUTURE": [3.0, 4.0, 9.0, 5.0],
            "SK_DPD": [0, 5, 0, 0],
            "SK_DPD_DEF": [0, 0, 0, 0],
        }
    )
    cards = pd.DataFrame(
        {
            "SK_ID_CURR": [2],
            "MONTHS_BALANCE": [-2],
            "AMT_BALANCE": [500.0],
            "AMT_CREDIT_LIMIT_ACTUAL": [1000.0],
            "AMT_DRAWINGS_CURRENT": [0.0],
            "AMT_PAYMENT_TOTAL_CURRENT": [np.nan],
            "SK_DPD": [0],
        }
    )
    # ids deliberately out of order: rows must follow the ids that were passed in
    return build_sequences([3, 2, 1], tiny_tables["bureau"], tiny_tables["bureau_balance"], pos, cards, n_months=12)


def test_sequence_values_by_hand(seqs):
    X, mask = seqs
    assert X.shape == (3, 12, len(CHANNELS)) and np.isfinite(X).all()
    one = X[2]
    assert one[-1, CH["POS_CONTRACTS"]] == pytest.approx(np.log1p(2))
    assert one[-1, CH["POS_INSTALMENTS_LEFT"]] == pytest.approx(np.log1p(7))
    assert one[-1, CH["POS_DPD"]] == pytest.approx(np.log1p(5))
    assert one[-1, CH["BB_WORST_DPD"]] == 1  # months 0 and -1 share the latest step; status 1 is the worst
    assert X[1, -2, CH["CC_UTILISATION"]] == pytest.approx(0.5)


def test_mask_marks_only_observed_months(seqs):
    X, mask = seqs
    assert not mask[0].any() and not X[0].any()  # applicant 3 has no history
    assert mask[2].tolist() == [False] * 10 + [True, True]
    assert sequence_aggregates(X, mask).iloc[0].isna().all()


def _net(torch):
    from credit_risk.deep import RepaymentTransformer

    torch.manual_seed(0)
    return RepaymentTransformer(n_num=4, cards=[3], n_channels=2, n_months=12, d=16, hidden=16).eval()


def test_masked_months_do_not_affect_the_score():
    torch = pytest.importorskip("torch")
    net = _net(torch)
    x, codes, seq = torch.randn(5, 4), torch.zeros(5, 1, dtype=torch.long), torch.randn(5, 12, 2)
    mask = torch.zeros(5, 12, dtype=torch.bool)
    mask[1:, 6:] = True  # row 0 has no history at all
    changed = seq.clone()
    changed[~mask] = 99.0
    a, b = net(x, codes, seq, mask), net(x, codes, changed, mask)
    assert torch.isfinite(a).all() and torch.allclose(a, b, atol=1e-5)
    changed = seq.clone()
    changed[1:, -1] += 3
    assert not torch.allclose(net(x, codes, changed, mask)[1:], a[1:], atol=1e-4)


def test_model_learns_a_pattern_visible_only_in_the_sequence():
    torch = pytest.importorskip("torch")
    from sklearn.metrics import roc_auc_score

    from credit_risk.deep import fit, predict

    g = torch.Generator().manual_seed(0)
    seq = torch.randn(3000, 12, 2, generator=g)
    y = (seq[:, -3:, 0].mean(1) > seq[:, :3, 0].mean(1)).float().numpy()  # recent months against early months
    data = (torch.randn(3000, 4, generator=g), torch.zeros(3000, 1, dtype=torch.long), seq, torch.ones(3000, 12).bool())
    tr, va = tuple(d[:2400] for d in data), tuple(d[2400:] for d in data)
    net = _net(torch)
    fit(net, tr, y[:2400], va, y[2400:], epochs=30, batch=64, lr=3e-3, patience=30, log=lambda m: None)
    assert roc_auc_score(y[2400:], predict(net, va)) > 0.9


def test_encoder_uses_training_rows_only_and_handles_unseen_levels():
    pytest.importorskip("torch")
    from credit_risk.deep import TabularEncoder

    train = pd.DataFrame({"a": [1.0, 2.0, np.nan, 3.0], "c": ["x", "y", "x", None]})
    enc = TabularEncoder().fit(train, ["a"], ["c"])
    x, codes = enc.transform(pd.DataFrame({"a": [1e9, np.nan], "c": ["new", "y"]}))
    assert x[0, 0] < 5  # clipped to the training range
    assert x[1, 1] == 1  # missing flag
    assert codes[0, 0] == 0 and codes[1, 0] == 2
