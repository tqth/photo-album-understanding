import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.stats import spearmanr

from photo_album.config import find_input, load_config
from photo_album.data import Album
from photo_album.importance import cut, ranking_scores, segment_scores
from photo_album.metrics import classification, decide
from photo_album.models import AttentionClassifier
from photo_album.splits import leakage, make_folds


def albums(n=203):
    return [Album(f"a{i}", [f"c{i % 7}"], 0, 1) for i in range(n)]


def test_folds_are_disjoint_balanced_and_repeatable():
    items = albums()
    folds = make_folds(items)
    tests = [a for s in folds.values() for a in s["test"]]
    assert sorted(tests) == sorted(a.id for a in items)
    assert max(len(s["test"]) for s in folds.values()) - min(
        len(s["test"]) for s in folds.values()) <= 1
    for split in folds.values():
        assert not leakage(split)
        assert len(split["train"]) + len(split["test"]) == len(items)
    assert folds == make_folds(list(reversed(items)))


@pytest.mark.parametrize("task,count", [("multi", 1883), ("single", 1520)])
def test_published_cufed_splits(task, count):
    folds = json.loads(Path(f"splits/cufed_{task}.json").read_text())
    assert sum(len(s["test"]) for s in folds.values()) == count
    assert not any(leakage(s) for s in folds.values())


def test_decide_keeps_one_or_two_labels():
    prob = np.array([[.1, .2, .3], [.6, .7, .8], [.9, .2, .6], [.9, .1, .2]])
    assert decide(prob, "multi").tolist() == [[0, 0, 1], [0, 1, 1], [1, 0, 1], [1, 0, 0]]
    assert decide(prob, "single").sum(1).tolist() == [1, 1, 1, 1]


def test_perfect_predictions_score_one():
    y = np.array([[1, 0, 0], [0, 1, 0]])  # third class never occurs and must not lower mAP
    scores = classification(y, y * .9 + .01, "single")
    assert scores["accuracy"] == scores["mAP"] == scores["f1"] == 1


def test_grouped_attention_matches_batched():
    torch.manual_seed(0)
    model = AttentionClassifier(8, 4)
    x = torch.randn(3, 5, 8) * 5
    logits, weights = model(x)
    grouped, flat = model.forward_groups(x.reshape(15, 8), [0, 5, 10])
    assert torch.allclose(logits, grouped, atol=1e-5)
    assert torch.allclose(weights.reshape(-1), flat, atol=1e-6)


def test_ranking_scores():
    truth = np.array([.1, .5, .9, .3, .2, .8])
    pred = np.array([1, 2, 3, 1, 2, 3.])
    scores = ranking_scores(pred, truth, [0, 3], (1, 3))
    expected = (1 + spearmanr([1, 2, 3], [.3, .2, .8]).statistic) / 2
    assert scores["spearman"] == pytest.approx(expected)
    assert scores["top1"] == scores["top3"] == 1


def test_cut_and_segment_scores():
    prob = np.array([[1, 0], [1, 0], [0, 1], [0, 1.]])
    assert cut(prob, 1.0) == [0, 2]
    assert cut(prob, 1.5) == [0]
    scores = segment_scores([0, 2], [0, 2], np.array([[.9, .1], [.1, .9]]), prob)
    assert scores["image_accuracy"] == scores["boundary_f1"] == 1


def test_overrides_and_input_search(tmp_path):
    cfg = load_config("configs/pec.yaml", ["train.epochs=20"])
    assert cfg["train"]["epochs"] == 20 and cfg["data"]["root"] == "auto"
    with pytest.raises(KeyError):
        load_config("configs/pec.yaml", ["train.epoch=20"])
    (tmp_path / "datasets/me/x/CUFED").mkdir(parents=True)
    (tmp_path / "datasets/me/x/CUFED/event_type.json").touch()
    assert find_input("CUFED/event_type.json", tmp_path).parent.name == "CUFED"
    with pytest.raises(FileNotFoundError):
        find_input("nothing.json", tmp_path)
