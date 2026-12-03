import re

import pytest
import torch

from afabench.common.saci_phi_methods import SaciPhiCubeNMAFAMethod, SaciPhiCubeNMRLActorAFAMethod


@pytest.mark.parametrize("method_cls", [SaciPhiCubeNMAFAMethod, SaciPhiCubeNMRLActorAFAMethod])
def test_bundle_does_not_store_or_reopen_local_cache(method_cls, tmp_path):
    path = tmp_path / "scores.pt"
    method_cls(mc_cache_path=str(path)).save(tmp_path)
    data = torch.load(tmp_path / "method.pt", weights_only=True)
    assert "mc_cache_path" not in data
    # Old bundles may name a cache on the machine that produced them.
    data["mc_cache_path"] = str(path)
    torch.save(data, tmp_path / "method.pt")
    assert method_cls.load(tmp_path, torch.device("cpu")).mc_cache_path is None


def test_cache_round_trip_uses_digest_keys(tmp_path):
    path = tmp_path / "scores.pt"
    settings = dict(score_variant="mc_shapley_raw", mc_cache_path=str(path),
                    hard_budget=2, mc_candidate_pool_size=3, mc_coalitions=2, mc_value_samples=4)
    method = SaciPhiCubeNMAFAMethod(**settings)
    features = torch.zeros(1, 55)
    mask = torch.zeros_like(features, dtype=torch.bool)
    selected = torch.zeros(1, 51, dtype=torch.bool)
    features[0, 5], mask[0, 5], selected[0, 1] = 0.123456, True, True
    expected = method.selection_scores(features, mask, selected)
    method.flush_score_cache()
    scores = torch.load(path, weights_only=True)["scores"]
    assert len(scores) == 1 and re.fullmatch(r"[0-9a-f]{64}", next(iter(scores)))
    restored = SaciPhiCubeNMAFAMethod(**settings)
    assert restored._mc_score_cache.keys() == scores.keys()
    torch.testing.assert_close(restored.selection_scores(features, mask, selected), expected)
