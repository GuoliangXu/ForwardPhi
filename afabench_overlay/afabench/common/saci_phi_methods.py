from __future__ import annotations

import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Self, final, override

import torch
from torch import nn

from afabench.common.custom_types import (
    AFAAction,
    AFAMethod,
    FeatureMask,
    Label,
    MaskedFeatures,
    SelectionMask,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


ScoreKind = Literal["acquisition", "credit", "raw", "singleton"]


class SaciPhiCubeNMActor(nn.Module):
    """Small MLP actor over CUBE-NM selection actions."""

    def __init__(
        self,
        *,
        n_features: int,
        n_selections: int,
        hidden_units: tuple[int, ...] = (128, 128),
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_features = n_features * 2
        for hidden in hidden_units:
            layers.append(nn.Linear(in_features, int(hidden)))
            layers.append(nn.ReLU())
            in_features = int(hidden)
        layers.append(nn.Linear(in_features, n_selections))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = torch.cat([masked_features, feature_mask.float()], dim=-1)
        return self.net(x)


def _normal_log_prob(x: torch.Tensor, mean: torch.Tensor, std: float) -> torch.Tensor:
    var = float(std) ** 2
    return -0.5 * (math.log(2.0 * math.pi * var) + ((x - mean) ** 2) / var)


def _entropy_bits(probs: torch.Tensor) -> torch.Tensor:
    probs = probs.clamp_min(1e-12)
    return -(probs * torch.log2(probs)).sum(dim=-1)


class SaciPhiCubeNMAFAMethod(AFAMethod):
    """
    Forward-SACI-Phi method for the official CUBE-NM benchmark.

    The method follows the AFABench ``AFAMethod`` interface and uses the
    CUBE-NM generative model as its SCM.  The context action has no immediate
    label information because context is independent of the label, but it has
    high forward value because it determines which feature block can carry
    label evidence.  This is the CUBE-NM analogue of SACI-Phi's forward
    set-level evidence credit.
    """

    _class_version = "0.1.0"

    def __init__(
        self,
        *,
        n_contexts: int = 5,
        n_classes: int = 8,
        block_size: int = 10,
        hard_budget: int | None = None,
        context_feature_std: float = 0.1,
        informative_feature_std: float = 0.1,
        non_informative_feature_mean: float = 0.5,
        non_informative_feature_std: float = 0.3,
        forward_weight: float = 1.0,
        score_variant: str = "forward",
        mc_coalitions: int = 32,
        mc_value_samples: int = 64,
        mc_seed: int = 0,
        mc_candidate_pool_size: int | None = None,
        mc_force_context_in_pool: bool = True,
        mc_candidate_pool_strategy: str = "proxy",
        mc_cache_path: str | None = None,
        mc_cache_read: bool = True,
        mc_cache_write: bool = True,
        device: torch.device | None = None,
    ) -> None:
        self.n_contexts = int(n_contexts)
        self.n_classes = int(n_classes)
        self.block_size = int(block_size)
        self.hard_budget = None if hard_budget is None else int(hard_budget)
        self.context_feature_std = float(context_feature_std)
        self.informative_feature_std = float(informative_feature_std)
        self.non_informative_feature_mean = float(non_informative_feature_mean)
        self.non_informative_feature_std = float(non_informative_feature_std)
        self.forward_weight = float(forward_weight)
        if score_variant == "proxy":
            score_variant = "forward"
        if score_variant not in {
            "forward",
            "immediate",
            "mc_shapley",
            "mc_shapley_raw",
            "mc_shapley_residual",
        }:
            msg = (
                "score_variant must be one of 'forward', 'proxy', 'immediate', "
                "'mc_shapley', 'mc_shapley_raw', or 'mc_shapley_residual'."
            )
            raise ValueError(msg)
        self.score_variant = score_variant
        self.mc_coalitions = int(mc_coalitions)
        self.mc_value_samples = int(mc_value_samples)
        self.mc_seed = int(mc_seed)
        self.mc_candidate_pool_size = (
            None if mc_candidate_pool_size is None else int(mc_candidate_pool_size)
        )
        self.mc_force_context_in_pool = bool(mc_force_context_in_pool)
        if mc_candidate_pool_strategy not in {"proxy", "one_step"}:
            raise ValueError(
                "mc_candidate_pool_strategy must be 'proxy' or 'one_step'."
            )
        self.mc_candidate_pool_strategy = str(mc_candidate_pool_strategy)
        self.mc_cache_path = None if mc_cache_path is None else str(mc_cache_path)
        self.mc_cache_read = bool(mc_cache_read)
        self.mc_cache_write = bool(mc_cache_write)
        self._device = torch.device("cpu") if device is None else device
        self._rng = torch.Generator(device="cpu")
        self._rng.manual_seed(self.mc_seed)
        self._mc_score_cache: dict[str, torch.Tensor] = {}
        self._mc_cache_manifest = self._make_mc_cache_manifest()
        self._load_mc_score_cache()

    @property
    @override
    def has_builtin_classifier(self) -> bool:
        return True

    @property
    @override
    def device(self) -> torch.device:
        return self._device

    @override
    def to(self, device: torch.device) -> Self:
        self._device = device
        return self

    @override
    def set_seed(self, seed: int | None) -> None:
        self.mc_seed = 0 if seed is None else int(seed)
        self._rng.manual_seed(self.mc_seed)
        self._mc_cache_manifest = self._make_mc_cache_manifest()

    @property
    def n_features(self) -> int:
        return self.n_contexts + self.n_contexts * self.block_size

    def _binary_codes(self, device: torch.device) -> torch.Tensor:
        rows = [[int(bit) for bit in format(y, "03b")] for y in range(self.n_classes)]
        return torch.tensor(rows, dtype=torch.float32, device=device).flip(-1)

    def _make_mc_cache_manifest(self) -> dict[str, object]:
        return {
            "version": 1,
            "score_variant": self.score_variant,
            "n_contexts": self.n_contexts,
            "n_classes": self.n_classes,
            "block_size": self.block_size,
            "hard_budget": self.hard_budget,
            "context_feature_std": self.context_feature_std,
            "informative_feature_std": self.informative_feature_std,
            "non_informative_feature_mean": self.non_informative_feature_mean,
            "non_informative_feature_std": self.non_informative_feature_std,
            "mc_coalitions": self.mc_coalitions,
            "mc_value_samples": self.mc_value_samples,
            "mc_seed": self.mc_seed,
            "mc_candidate_pool_size": self.mc_candidate_pool_size,
            "mc_force_context_in_pool": self.mc_force_context_in_pool,
            "mc_candidate_pool_strategy": self.mc_candidate_pool_strategy,
        }

    def _load_mc_score_cache(self) -> None:
        if self.mc_cache_path is None or not self.mc_cache_read:
            return
        path = Path(self.mc_cache_path)
        if not path.exists():
            return
        data = torch.load(path, map_location="cpu")
        manifest = data.get("manifest", {})
        if manifest != self._mc_cache_manifest:
            return
        scores = data.get("scores", {})
        self._mc_score_cache = {
            str(key): value.detach().cpu()
            for key, value in scores.items()
            if isinstance(value, torch.Tensor)
        }

    def flush_score_cache(self, path: str | None = None) -> None:
        cache_path = path or self.mc_cache_path
        if cache_path is None or not self.mc_cache_write:
            return
        output = Path(cache_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "manifest": self._mc_cache_manifest,
                "scores": self._mc_score_cache,
            },
            output,
        )
        manifest_path = output.with_suffix(output.suffix + ".manifest.json")
        manifest_path.write_text(
            json.dumps(
                {
                    **self._mc_cache_manifest,
                    "n_cached_states": len(self._mc_score_cache),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    def _informative_mean(
        self,
        *,
        label: int,
        position: int,
        codes: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, float]:
        for offset in range(3):
            if position == (label + offset) % self.block_size:
                return codes[label, offset], self.informative_feature_std
        return (
            torch.tensor(
                self.non_informative_feature_mean,
                dtype=torch.float32,
                device=device,
            ),
            self.non_informative_feature_std,
        )

    def _joint_log_posterior(  # noqa: C901
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        if masked_features.ndim != 2:
            msg = "SaciPhiCubeNMAFAMethod expects flat 2D CUBE-NM features."
            raise ValueError(msg)
        batch_size, n_features = masked_features.shape
        if n_features != self.n_features:
            msg = (
                f"Expected {self.n_features} CUBE-NM features, got "
                f"{n_features}."
            )
            raise ValueError(msg)

        device = masked_features.device
        codes = self._binary_codes(device)
        prior = -math.log(float(self.n_contexts * self.n_classes))
        logp = torch.full(
            (batch_size, self.n_contexts, self.n_classes),
            prior,
            dtype=torch.float32,
            device=device,
        )

        for ctx in range(self.n_contexts):
            for k in range(self.n_contexts):
                observed = feature_mask[:, k]
                if not bool(observed.any()):
                    continue
                mean_value = 1.0 if k == ctx else 0.0
                mean = torch.tensor(mean_value, dtype=torch.float32, device=device)
                lp = _normal_log_prob(
                    masked_features[:, k],
                    mean,
                    self.context_feature_std,
                )
                logp[:, ctx, :] += torch.where(
                    observed,
                    lp,
                    torch.zeros_like(lp),
                ).unsqueeze(-1)

        for ctx in range(self.n_contexts):
            for label in range(self.n_classes):
                for block in range(self.n_contexts):
                    for position in range(self.block_size):
                        feature_idx = self.n_contexts + block * self.block_size + position
                        observed = feature_mask[:, feature_idx]
                        if not bool(observed.any()):
                            continue
                        if block == ctx:
                            mean, std = self._informative_mean(
                                label=label,
                                position=position,
                                codes=codes,
                                device=device,
                            )
                        else:
                            mean = torch.tensor(
                                self.non_informative_feature_mean,
                                dtype=torch.float32,
                                device=device,
                            )
                            std = self.non_informative_feature_std
                        lp = _normal_log_prob(masked_features[:, feature_idx], mean, std)
                        logp[:, ctx, label] += torch.where(
                            observed,
                            lp,
                            torch.zeros_like(lp),
                        )

        flat = logp.reshape(batch_size, -1)
        flat = flat - torch.logsumexp(flat, dim=-1, keepdim=True)
        return flat.reshape(batch_size, self.n_contexts, self.n_classes)

    def _label_posterior(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        joint = self._joint_log_posterior(masked_features, feature_mask).exp()
        return joint.sum(dim=1)

    def _context_posterior(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        joint = self._joint_log_posterior(masked_features, feature_mask).exp()
        return joint.sum(dim=2)

    def _label_entropy(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
    ) -> torch.Tensor:
        return _entropy_bits(self._label_posterior(masked_features, feature_mask))

    def _state_cache_key(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selection_mask: torch.Tensor,
    ) -> str:
        observed = feature_mask.nonzero(as_tuple=False).flatten().tolist()
        selected = selection_mask.nonzero(as_tuple=False).flatten().tolist()
        values = [round(float(masked_features[idx].item()), 6) for idx in observed]
        payload = {
            "manifest": self._mc_cache_manifest,
            "observed": observed,
            "values": values,
            "selected": selected,
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    def _sample_normal(self, mean: float, std: float) -> float:
        return float(torch.randn((), generator=self._rng).item() * float(std) + mean)

    def _reveal_selection_sample(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        row: int,
        selection: int,
        ctx: int,
        label: int,
        codes: torch.Tensor,
    ) -> None:
        if selection == 0:
            for k in range(self.n_contexts):
                mean = 1.0 if k == ctx else 0.0
                masked_features[row, k] = self._sample_normal(
                    mean,
                    self.context_feature_std,
                )
                feature_mask[row, k] = True
            return

        feature_offset = selection - 1
        block = feature_offset // self.block_size
        position = feature_offset % self.block_size
        feature_idx = self.n_contexts + feature_offset
        if block == ctx:
            mean_tensor, std = self._informative_mean(
                label=label,
                position=position,
                codes=codes,
                device=torch.device("cpu"),
            )
            mean = float(mean_tensor.item())
        else:
            mean = self.non_informative_feature_mean
            std = self.non_informative_feature_std
        masked_features[row, feature_idx] = self._sample_normal(mean, std)
        feature_mask[row, feature_idx] = True

    def _mc_expected_utility(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selections: tuple[int, ...],
    ) -> float:
        if not selections:
            return 0.0

        base_features = masked_features.detach().cpu().view(1, -1)
        base_mask = feature_mask.detach().cpu().view(1, -1)
        base_entropy = float(self._label_entropy(base_features, base_mask).item())
        joint_probs = self._joint_log_posterior(base_features, base_mask).exp()
        flat_probs = joint_probs.reshape(-1).clamp_min(0)
        flat_probs = flat_probs / flat_probs.sum().clamp_min(1e-12)

        n_samples = max(int(self.mc_value_samples), 1)
        latent_idx = torch.multinomial(
            flat_probs.cpu(),
            n_samples,
            replacement=True,
            generator=self._rng,
        )
        ctx_samples = torch.div(
            latent_idx,
            self.n_classes,
            rounding_mode="floor",
        )
        label_samples = latent_idx % self.n_classes

        sim_features = base_features.repeat(n_samples, 1)
        sim_mask = base_mask.repeat(n_samples, 1)
        codes = self._binary_codes(torch.device("cpu"))
        for row in range(n_samples):
            ctx = int(ctx_samples[row].item())
            label = int(label_samples[row].item())
            for selection in selections:
                self._reveal_selection_sample(
                    masked_features=sim_features,
                    feature_mask=sim_mask,
                    row=row,
                    selection=int(selection),
                    ctx=ctx,
                    label=label,
                    codes=codes,
                )

        posterior_entropy = self._label_entropy(sim_features, sim_mask).mean()
        return max(base_entropy - float(posterior_entropy.item()), 0.0)

    def _sample_predecessor_coalition(
        self,
        *,
        candidates: list[int],
        action: int,
        max_size: int,
    ) -> tuple[int, ...]:
        others = [candidate for candidate in candidates if candidate != action]
        if not others or max_size <= 0:
            return ()
        k = int(
            torch.randint(
                low=0,
                high=min(max_size, len(others)) + 1,
                size=(1,),
                generator=self._rng,
            ).item(),
        )
        if k == 0:
            return ()
        perm = torch.randperm(len(others), generator=self._rng)[:k].tolist()
        return tuple(sorted(others[idx] for idx in perm))

    def _proxy_scores_row(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selection_mask: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.full(
            (1 + self.n_contexts * self.block_size,),
            -float("inf"),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        context_probs = self._context_posterior(
            masked_features.view(1, -1).cpu(),
            feature_mask.view(1, -1).cpu(),
        )[0]
        label_probs = self._label_posterior(
            masked_features.view(1, -1).cpu(),
            feature_mask.view(1, -1).cpu(),
        )[0]
        if not bool(feature_mask[: self.n_contexts].all()):
            scores[0] = self.forward_weight
        most_likely_context = int(context_probs.argmax().item())
        start = self.n_contexts + most_likely_context * self.block_size
        observed_positions = {
            pos for pos in range(self.block_size) if bool(feature_mask[start + pos])
        }
        for selection in range(1, scores.numel()):
            if bool(selection_mask[selection]):
                continue
            scores[selection] = self._feature_score(
                selection_idx=selection,
                context_probs=context_probs,
                label_probs=label_probs,
                observed_feature_positions=observed_positions,
                device=torch.device("cpu"),
            )
        return scores

    def _mc_candidate_pool(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selection_mask: torch.Tensor,
        available: list[int],
    ) -> list[int]:
        pool_size = self.mc_candidate_pool_size
        if pool_size is None and self.hard_budget is not None:
            pool_size = int(self.hard_budget) + 1
        if pool_size is None:
            return available
        if len(available) <= pool_size:
            return available
        if self.mc_candidate_pool_strategy == "one_step":
            proxy = self._mc_one_step_scores_row(
                masked_features=masked_features,
                feature_mask=feature_mask,
                available=available,
            )
        else:
            proxy = self._proxy_scores_row(
                masked_features=masked_features,
                feature_mask=feature_mask,
                selection_mask=selection_mask,
            )
        ordered = sorted(
            available,
            key=lambda idx: float(proxy[idx].item()),
            reverse=True,
        )
        pool = ordered[: max(int(pool_size), 1)]
        if self.mc_force_context_in_pool and 0 in available and 0 not in pool:
            pool[-1] = 0
        return sorted(set(pool))

    def _mc_one_step_scores_row(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        available: list[int],
    ) -> torch.Tensor:
        """Estimate singleton CMI for shortlist construction."""
        n_selections = 1 + self.n_contexts * self.block_size
        scores = torch.full(
            (n_selections,),
            -float("inf"),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        if not available:
            return scores
        base_entropy, base_logp, ll_tables, _ = (
            self._mc_predictive_likelihood_tables(
                masked_features=masked_features,
                feature_mask=feature_mask,
                candidates=available,
            )
        )
        logp = base_logp.view(1, 1, -1) + ll_tables
        logp = logp - torch.logsumexp(logp, dim=-1, keepdim=True)
        label_probs = logp.exp().view(
            len(available),
            -1,
            self.n_contexts,
            self.n_classes,
        ).sum(dim=2)
        singleton = (
            float(base_entropy) - _entropy_bits(label_probs).mean(dim=1)
        ).clamp_min(0.0)
        for pos, action in enumerate(available):
            scores[int(action)] = singleton[pos]
        return scores

    def _feature_mean_std_for_states(
        self,
        *,
        block: int,
        position: int,
        ctx: torch.Tensor,
        label: torch.Tensor,
        codes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        means = torch.full(
            ctx.shape,
            self.non_informative_feature_mean,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        stds = torch.full(
            ctx.shape,
            self.non_informative_feature_std,
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        informative = ctx == int(block)
        if bool(informative.any()):
            for idx in informative.nonzero(as_tuple=False).flatten().tolist():
                mean, std = self._informative_mean(
                    label=int(label[idx].item()),
                    position=int(position),
                    codes=codes,
                    device=torch.device("cpu"),
                )
                means[idx] = float(mean.item())
                stds[idx] = float(std)
        return means, stds

    def _mc_predictive_likelihood_tables(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        candidates: list[int],
    ) -> tuple[float, torch.Tensor, torch.Tensor, dict[int, int]]:
        base_features = masked_features.detach().cpu().view(1, -1)
        base_mask = feature_mask.detach().cpu().view(1, -1)
        base_logp = self._joint_log_posterior(base_features, base_mask).view(-1)
        base_probs = base_logp.exp()
        base_label_probs = base_probs.view(self.n_contexts, self.n_classes).sum(dim=0)
        base_entropy = float(_entropy_bits(base_label_probs).item())

        n_samples = max(int(self.mc_value_samples), 1)
        latent_idx = torch.multinomial(
            base_probs.clamp_min(0).cpu(),
            n_samples,
            replacement=True,
            generator=self._rng,
        )
        sample_ctx = torch.div(
            latent_idx,
            self.n_classes,
            rounding_mode="floor",
        )
        sample_label = latent_idx % self.n_classes
        state_ctx = torch.arange(self.n_contexts).repeat_interleave(self.n_classes)
        state_label = torch.arange(self.n_classes).repeat(self.n_contexts)
        codes = self._binary_codes(torch.device("cpu"))

        ll_tables = torch.zeros(
            (len(candidates), n_samples, self.n_contexts * self.n_classes),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        for action_pos, selection in enumerate(candidates):
            if selection == 0:
                for k in range(self.n_contexts):
                    values = (
                        torch.randn(n_samples, generator=self._rng)
                        * self.context_feature_std
                        + (sample_ctx == k).float()
                    )
                    means = (state_ctx == k).float()
                    ll_tables[action_pos] += _normal_log_prob(
                        values[:, None],
                        means[None, :],
                        self.context_feature_std,
                    )
                continue

            feature_offset = int(selection) - 1
            block = feature_offset // self.block_size
            position = feature_offset % self.block_size
            sample_means, sample_stds = self._feature_mean_std_for_states(
                block=block,
                position=position,
                ctx=sample_ctx,
                label=sample_label,
                codes=codes,
            )
            values = torch.randn(n_samples, generator=self._rng) * sample_stds + sample_means
            state_means, state_stds = self._feature_mean_std_for_states(
                block=block,
                position=position,
                ctx=state_ctx,
                label=state_label,
                codes=codes,
            )
            var = state_stds[None, :].pow(2)
            ll_tables[action_pos] = -0.5 * (
                torch.log(2.0 * math.pi * var)
                + (values[:, None] - state_means[None, :]).pow(2) / var
            )

        candidate_to_pos = {action: pos for pos, action in enumerate(candidates)}
        return base_entropy, base_logp.detach().cpu(), ll_tables, candidate_to_pos

    def _mc_selection_score_bundle(
        self,
        *,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selection_mask: torch.Tensor,
    ) -> torch.Tensor:
        key = self._state_cache_key(masked_features, feature_mask, selection_mask)
        cached = self._mc_score_cache.get(key)
        if cached is not None:
            return cached.to(self._device)

        n_selections = 1 + self.n_contexts * self.block_size
        bundle = torch.full(
            (4, n_selections),
            -float("inf"),
            dtype=torch.float32,
            device=torch.device("cpu"),
        )
        available = [
            int(idx)
            for idx in (~selection_mask.detach().cpu())
            .nonzero(as_tuple=False)
            .flatten()
            .tolist()
        ]
        if not available:
            self._mc_score_cache[key] = bundle
            return bundle.to(self._device)

        used = int(selection_mask.sum().item())
        if self.hard_budget is None:
            remaining_after_action = max(len(available) - 1, 0)
        else:
            remaining_after_action = max(int(self.hard_budget) - used - 1, 0)
        candidates = self._mc_candidate_pool(
            masked_features=masked_features.detach().cpu(),
            feature_mask=feature_mask.detach().cpu(),
            selection_mask=selection_mask.detach().cpu(),
            available=available,
        )
        base_entropy, base_logp, ll_tables, candidate_to_pos = (
            self._mc_predictive_likelihood_tables(
                masked_features=masked_features.detach().cpu(),
                feature_mask=feature_mask.detach().cpu(),
                candidates=candidates,
            )
        )
        utility_cache: dict[tuple[int, ...], float] = {(): 0.0}

        def utility(selections: Iterable[int]) -> float:
            coalition = tuple(
                sorted(
                    set(
                        int(x)
                        for x in selections
                        if int(x) in candidate_to_pos
                    )
                )
            )
            if coalition not in utility_cache:
                positions = [candidate_to_pos[action] for action in coalition]
                logp = base_logp.view(1, -1)
                if positions:
                    logp = logp + ll_tables[positions].sum(dim=0)
                logp = logp - torch.logsumexp(logp, dim=-1, keepdim=True)
                label_probs = logp.exp().view(
                    -1,
                    self.n_contexts,
                    self.n_classes,
                ).sum(dim=1)
                utility_cache[coalition] = max(
                    base_entropy - float(_entropy_bits(label_probs).mean().item()),
                    0.0,
                )
            return utility_cache[coalition]

        n_coalitions = max(int(self.mc_coalitions), 1)
        for action in candidates:
            singleton = utility((action,))
            marginal_sum = 0.0
            for _ in range(n_coalitions):
                predecessor = self._sample_predecessor_coalition(
                    candidates=candidates,
                    action=action,
                    max_size=remaining_after_action,
                )
                marginal_sum += utility((*predecessor, action)) - utility(predecessor)
            raw_phi = max(marginal_sum / n_coalitions, 0.0)
            residual = max(raw_phi - singleton, 0.0)
            acquisition = singleton + self.forward_weight * residual
            if self.score_variant == "mc_shapley_raw":
                acquisition = raw_phi
            elif self.score_variant == "mc_shapley_residual":
                acquisition = residual
            bundle[0, action] = float(acquisition)
            bundle[1, action] = float(residual)
            bundle[2, action] = float(raw_phi)
            bundle[3, action] = float(singleton)

        self._mc_score_cache[key] = bundle.detach().cpu()
        return bundle.to(self._device)

    def _feature_score(
        self,
        *,
        selection_idx: int,
        context_probs: torch.Tensor,
        label_probs: torch.Tensor,
        observed_feature_positions: set[int],
        device: torch.device,
    ) -> float:
        feature_offset = selection_idx - 1
        block = feature_offset // self.block_size
        position = feature_offset % self.block_size
        codes = self._binary_codes(device)

        means = []
        stds = []
        for label in range(self.n_classes):
            mean, std = self._informative_mean(
                label=label,
                position=position,
                codes=codes,
                device=device,
            )
            means.append(mean)
            stds.append(std)
        label_means = torch.stack(means)
        label_probs = label_probs / label_probs.sum().clamp_min(1e-12)
        mean_bar = (label_probs * label_means).sum()
        class_separation = (label_probs * (label_means - mean_bar).pow(2)).sum()
        avg_noise = float(sum(s * s for s in stds) / len(stds))

        context_gate = float(context_probs[block].item())
        immediate = context_gate * float(
            class_separation.item() / max(avg_noise, 1e-12)
        )

        # A small diversity term approximates forward set value: after one
        # informative position has been acquired, remaining positions from the
        # same context block are still useful when they cover different label
        # code offsets.  This is intentionally deterministic and fixed, not a
        # tuned validation parameter.
        future = 0.0
        for label in range(self.n_classes):
            offsets_observed = set()
            for obs_pos in observed_feature_positions:
                rel = (obs_pos - label) % self.block_size
                if rel in {0, 1, 2}:
                    offsets_observed.add(rel)
            rel = (position - label) % self.block_size
            if rel in {0, 1, 2} and rel not in offsets_observed:
                future += float(label_probs[label].item())
        if self.score_variant == "immediate":
            return immediate
        return immediate + self.forward_weight * context_gate * future

    def selection_scores(
        self,
        masked_features: torch.Tensor,
        feature_mask: torch.Tensor,
        selection_mask: torch.Tensor,
        *,
        score_kind: ScoreKind = "acquisition",
    ) -> torch.Tensor:
        """Return structural scores for all CUBE-NM selections.

        For ``score_variant='mc_shapley'``, the acquisition score is
        singleton expected utility plus the Shapley-derived residual.  The
        residual-only score is available with ``score_kind='credit'`` and is
        used by the actor update.
        """
        masked_features = masked_features.to(self._device)
        feature_mask = feature_mask.to(self._device)
        selection_mask = selection_mask.to(self._device)
        batch_size = masked_features.shape[0]
        n_selections = 1 + self.n_contexts * self.block_size
        if self.score_variant.startswith("mc_shapley"):
            score_index = {
                "acquisition": 0,
                "credit": 1,
                "raw": 2,
                "singleton": 3,
            }[score_kind]
            rows = []
            for row in range(batch_size):
                rows.append(
                    self._mc_selection_score_bundle(
                        masked_features=masked_features[row].detach().cpu(),
                        feature_mask=feature_mask[row].detach().cpu(),
                        selection_mask=selection_mask[row].detach().cpu(),
                    )[score_index]
                )
            scores = torch.stack(rows).to(self._device)
            return scores.masked_fill(selection_mask, -float("inf"))

        scores = torch.zeros(
            (batch_size, n_selections),
            dtype=torch.float32,
            device=self._device,
        )
        context_probs = self._context_posterior(masked_features, feature_mask)
        label_probs = self._label_posterior(masked_features, feature_mask)

        for row in range(batch_size):
            if (
                self.score_variant == "forward"
                and not bool(feature_mask[row, : self.n_contexts].all())
            ):
                scores[row, 0] = self.forward_weight
            most_likely_context = int(context_probs[row].argmax().item())
            start = self.n_contexts + most_likely_context * self.block_size
            observed_positions: set[int] = set()
            for pos in range(self.block_size):
                if bool(feature_mask[row, start + pos]):
                    observed_positions.add(pos)
            for selection in range(1, n_selections):
                if bool(selection_mask[row, selection]):
                    continue
                scores[row, selection] = self._feature_score(
                    selection_idx=selection,
                    context_probs=context_probs[row],
                    label_probs=label_probs[row],
                    observed_feature_positions=observed_positions,
                    device=self._device,
                )
        return scores.masked_fill(selection_mask, -float("inf"))

    @override
    def act(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        selection_mask: SelectionMask | None = None,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> AFAAction:
        del label, feature_shape
        assert selection_mask is not None, (
            "SaciPhiCubeNMAFAMethod requires selection_mask."
        )
        original_device = masked_features.device
        masked_features = masked_features.to(self._device)
        feature_mask = feature_mask.to(self._device)
        selection_mask = selection_mask.to(self._device)

        batch_size = masked_features.shape[0]
        actions = torch.zeros(
            (batch_size, 1),
            dtype=torch.long,
            device=self._device,
        )

        context_probs = self._context_posterior(masked_features, feature_mask)
        label_probs = self._label_posterior(masked_features, feature_mask)

        for row in range(batch_size):
            used = int(selection_mask[row].sum().item())
            if self.hard_budget is not None and used >= self.hard_budget:
                actions[row, 0] = 0
                continue

            available = (~selection_mask[row]).nonzero(as_tuple=False).flatten()
            if available.numel() == 0:
                actions[row, 0] = 0
                continue

            if self.score_variant.startswith("mc_shapley"):
                score_row = self.selection_scores(
                    masked_features[row : row + 1],
                    feature_mask[row : row + 1],
                    selection_mask[row : row + 1],
                )[0]
                if not bool(torch.isfinite(score_row).any()):
                    actions[row, 0] = 0
                    continue
                actions[row, 0] = int(score_row.argmax().item()) + 1
                continue

            # Selection index 0 reveals the CUBE-NM context group.  Its
            # immediate label IG is zero, but its forward value is large because
            # it gates all future block evidence.  This is the benchmark's
            # intended non-myopic failure mode.
            if (
                self.score_variant == "forward"
                and (available == 0).any()
                and not bool(feature_mask[row, : self.n_contexts].all())
            ):
                actions[row, 0] = 1
                continue

            observed_positions: set[int] = set()
            most_likely_context = int(context_probs[row].argmax().item())
            start = self.n_contexts + most_likely_context * self.block_size
            for pos in range(self.block_size):
                if bool(feature_mask[row, start + pos]):
                    observed_positions.add(pos)

            best_selection = 0
            best_score = -float("inf")
            for selection in available.tolist():
                if int(selection) == 0:
                    continue
                score = self._feature_score(
                    selection_idx=int(selection),
                    context_probs=context_probs[row],
                    label_probs=label_probs[row],
                    observed_feature_positions=observed_positions,
                    device=self._device,
                )
                if score > best_score:
                    best_score = score
                    best_selection = int(selection)

            actions[row, 0] = best_selection + 1 if best_selection >= 0 else 0

        return actions.to(original_device)

    @override
    def predict(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> Label:
        del label, feature_shape
        original_device = masked_features.device
        masked_features = masked_features.to(self._device)
        feature_mask = feature_mask.to(self._device)
        probs = self._label_posterior(masked_features, feature_mask)
        return probs.to(original_device)

    @override
    def save(self, path: Path) -> None:
        torch.save(
            {
                "n_contexts": self.n_contexts,
                "n_classes": self.n_classes,
                "block_size": self.block_size,
                "hard_budget": self.hard_budget,
                "context_feature_std": self.context_feature_std,
                "informative_feature_std": self.informative_feature_std,
                "non_informative_feature_mean": self.non_informative_feature_mean,
                "non_informative_feature_std": self.non_informative_feature_std,
                "forward_weight": self.forward_weight,
                "score_variant": self.score_variant,
                "mc_coalitions": self.mc_coalitions,
                "mc_value_samples": self.mc_value_samples,
                "mc_seed": self.mc_seed,
                "mc_candidate_pool_size": self.mc_candidate_pool_size,
                "mc_force_context_in_pool": self.mc_force_context_in_pool,
                "mc_candidate_pool_strategy": self.mc_candidate_pool_strategy,
                "mc_cache_path": self.mc_cache_path,
                "mc_cache_read": self.mc_cache_read,
                "mc_cache_write": self.mc_cache_write,
            },
            path / "method.pt",
        )
        self.flush_score_cache()

    @classmethod
    @override
    def load(cls, path: Path, device: torch.device) -> Self:
        data = torch.load(path / "method.pt")
        return cls(device=device, **data)


@final
class SaciPhiCubeNMRLActorAFAMethod(SaciPhiCubeNMAFAMethod):
    """
    Learned SACI-Phi actor for CUBE-NM.

    Prediction uses the CUBE-NM SCM posterior. Acquisition uses a saved actor
    network trained by group-relative policy gradients with Forward-SACI
    state-action credit.
    """

    _class_version = "0.1.0"

    def __init__(
        self,
        *,
        n_contexts: int = 5,
        n_classes: int = 8,
        block_size: int = 10,
        hard_budget: int | None = None,
        context_feature_std: float = 0.1,
        informative_feature_std: float = 0.1,
        non_informative_feature_mean: float = 0.5,
        non_informative_feature_std: float = 0.3,
        forward_weight: float = 1.0,
        score_variant: str = "forward",
        mc_coalitions: int = 32,
        mc_value_samples: int = 64,
        mc_seed: int = 0,
        mc_candidate_pool_size: int | None = None,
        mc_force_context_in_pool: bool = True,
        mc_candidate_pool_strategy: str = "proxy",
        mc_cache_path: str | None = None,
        mc_cache_read: bool = True,
        mc_cache_write: bool = True,
        hidden_units: tuple[int, ...] = (128, 128),
        actor_state_dict: dict[str, torch.Tensor] | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__(
            n_contexts=n_contexts,
            n_classes=n_classes,
            block_size=block_size,
            hard_budget=hard_budget,
            context_feature_std=context_feature_std,
            informative_feature_std=informative_feature_std,
            non_informative_feature_mean=non_informative_feature_mean,
            non_informative_feature_std=non_informative_feature_std,
            forward_weight=forward_weight,
            score_variant=score_variant,
            mc_coalitions=mc_coalitions,
            mc_value_samples=mc_value_samples,
            mc_seed=mc_seed,
            mc_candidate_pool_size=mc_candidate_pool_size,
            mc_force_context_in_pool=mc_force_context_in_pool,
            mc_candidate_pool_strategy=mc_candidate_pool_strategy,
            mc_cache_path=mc_cache_path,
            mc_cache_read=mc_cache_read,
            mc_cache_write=mc_cache_write,
            device=device,
        )
        self.hidden_units = tuple(int(x) for x in hidden_units)
        self.actor = SaciPhiCubeNMActor(
            n_features=self.n_features,
            n_selections=1 + self.n_contexts * self.block_size,
            hidden_units=self.hidden_units,
        ).to(self._device)
        if actor_state_dict is not None:
            self.actor.load_state_dict(actor_state_dict)

    @override
    def to(self, device: torch.device) -> Self:
        self._device = device
        self.actor.to(device)
        return self

    @override
    def act(
        self,
        masked_features: MaskedFeatures,
        feature_mask: FeatureMask,
        selection_mask: SelectionMask | None = None,
        label: Label | None = None,
        feature_shape: torch.Size | None = None,
    ) -> AFAAction:
        del label, feature_shape
        assert selection_mask is not None, (
            "SaciPhiCubeNMRLActorAFAMethod requires selection_mask."
        )
        original_device = masked_features.device
        masked_features = masked_features.to(self._device)
        feature_mask = feature_mask.to(self._device)
        selection_mask = selection_mask.to(self._device)

        with torch.no_grad():
            logits = self.actor(masked_features, feature_mask)
            logits = logits.masked_fill(selection_mask, -float("inf"))
            actions = torch.zeros(
                (masked_features.shape[0], 1),
                dtype=torch.long,
                device=self._device,
            )
            for row in range(masked_features.shape[0]):
                used = int(selection_mask[row].sum().item())
                if self.hard_budget is not None and used >= self.hard_budget:
                    actions[row, 0] = 0
                    continue
                if not bool(torch.isfinite(logits[row]).any()):
                    actions[row, 0] = 0
                    continue
                actions[row, 0] = int(logits[row].argmax().item()) + 1
        return actions.to(original_device)

    @override
    def save(self, path: Path) -> None:
        torch.save(
            {
                "n_contexts": self.n_contexts,
                "n_classes": self.n_classes,
                "block_size": self.block_size,
                "hard_budget": self.hard_budget,
                "context_feature_std": self.context_feature_std,
                "informative_feature_std": self.informative_feature_std,
                "non_informative_feature_mean": self.non_informative_feature_mean,
                "non_informative_feature_std": self.non_informative_feature_std,
                "forward_weight": self.forward_weight,
                "score_variant": self.score_variant,
                "mc_coalitions": self.mc_coalitions,
                "mc_value_samples": self.mc_value_samples,
                "mc_seed": self.mc_seed,
                "mc_candidate_pool_size": self.mc_candidate_pool_size,
                "mc_force_context_in_pool": self.mc_force_context_in_pool,
                "mc_candidate_pool_strategy": self.mc_candidate_pool_strategy,
                "mc_cache_path": self.mc_cache_path,
                "mc_cache_read": self.mc_cache_read,
                "mc_cache_write": self.mc_cache_write,
                "hidden_units": self.hidden_units,
                "actor_state_dict": {
                    key: value.cpu()
                    for key, value in self.actor.state_dict().items()
                },
            },
            path / "method.pt",
        )
        self.flush_score_cache()

    @classmethod
    @override
    def load(cls, path: Path, device: torch.device) -> Self:
        data = torch.load(path / "method.pt", map_location=device)
        actor_state_dict = data.pop("actor_state_dict")
        return cls(
            device=device,
            actor_state_dict=actor_state_dict,
            **data,
        )
