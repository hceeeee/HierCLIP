import torch
import torch.nn.functional as F

from src.inference.predict import PathWeightedPredictor


def _manual_sum_scores(logits_per_level, paths, weights):
    batch_size = logits_per_level[0].shape[0]
    num_paths, num_levels = paths.shape
    scores = torch.zeros(batch_size, num_paths)
    for level in range(num_levels):
        log_probs = F.log_softmax(logits_per_level[level], dim=-1)
        path_indices = paths[:, level]
        scores += weights[:, level].unsqueeze(1) * log_probs.index_select(1, path_indices)
    return scores


def _manual_masked_avg(logits_per_level, paths, weights, mask):
    batch_size = logits_per_level[0].shape[0]
    num_paths, num_levels = paths.shape
    num = torch.zeros(batch_size, num_paths)
    denom = torch.zeros(batch_size, num_paths)
    for level in range(num_levels):
        log_probs = F.log_softmax(logits_per_level[level], dim=-1)
        path_indices = paths[:, level]
        level_mask = mask[:, level].unsqueeze(0)
        weighted = weights[:, level].unsqueeze(1) * level_mask
        num += weighted * log_probs.index_select(1, path_indices)
        denom += weighted
    denom = denom.clamp_min(1e-8)
    return num / denom


def test_fixed_depth_argmax_matches_sum():
    torch.manual_seed(0)
    paths = torch.tensor([[0, 1], [1, 0]])
    weights = torch.tensor([[0.3, 0.7], [0.6, 0.4]])
    logits_per_level = [
        torch.randn(2, 2),
        torch.randn(2, 2),
    ]

    predictor = PathWeightedPredictor(paths, beam_size=None)
    result = predictor(logits_per_level, weights)
    best_indices_new = result["best_indices"]

    # Old behaviour (weighted sum) argmax should match new average when mask is all ones.
    old_scores = _manual_sum_scores(logits_per_level, paths, weights)
    best_indices_old = old_scores.argmax(dim=1)
    assert torch.equal(best_indices_new, best_indices_old)


def test_variable_length_mask_weighted_average():
    paths = torch.tensor([[0, 0], [1, 0]])
    mask = torch.tensor([[1, 1], [1, 0]], dtype=torch.float32)
    weights = torch.tensor([[0.2, 0.8]])
    # Encourage first path at level 1, second path only uses level 0
    logits_per_level = [
        torch.tensor([[2.0, 1.0]]),  # level 0
        torch.tensor([[1.0, 4.0]]),  # level 1
    ]

    predictor = PathWeightedPredictor(paths, beam_size=None, mask=mask)
    result = predictor(logits_per_level, weights)
    best_indices = result["best_indices"]

    expected_scores = _manual_masked_avg(logits_per_level, paths, weights, mask)
    expected_best = expected_scores.argmax(dim=1)
    assert torch.equal(best_indices, expected_best)
