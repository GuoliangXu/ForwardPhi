import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf
from torch.distributions import Categorical
from torch.utils.data import DataLoader

from afabench.common.bundle import load_bundle, save_bundle
from afabench.common.saci_phi_methods import SaciPhiCubeNMRLActorAFAMethod
from afabench.common.utils import initialize_wandb_run, set_seed

if TYPE_CHECKING:
    from afabench.common.custom_types import AFADataset

log = logging.getLogger(__name__)


def _unmask_cube_nm(
    *,
    features: torch.Tensor,
    feature_mask: torch.Tensor,
    selection_mask: torch.Tensor,
    selections: torch.Tensor,
    n_contexts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    next_feature_mask = feature_mask.clone()
    batch = torch.arange(features.shape[0], device=features.device)
    for row, selection in enumerate(selections.tolist()):
        if int(selection) == 0:
            next_feature_mask[row, :n_contexts] = True
        else:
            next_feature_mask[row, n_contexts + int(selection) - 1] = True
    next_masked_features = features.clone()
    next_masked_features[~next_feature_mask] = 0.0
    next_selection_mask = selection_mask.clone()
    next_selection_mask[batch, selections] = True
    return next_masked_features, next_feature_mask, next_selection_mask


def _rollout_loss(  # noqa: PLR0915
    *,
    method: SaciPhiCubeNMRLActorAFAMethod,
    features: torch.Tensor,
    labels: torch.Tensor,
    hard_budget: int,
    entropy_bonus: float,
    bc_weight: float,
    bc_temperature: float,
    use_group_advantage: bool,
    use_forward_credit: bool,
    use_distillation: bool,
    shuffle_credit: bool,
    teacher_forcing: bool,
    bc_target_mode: str,
    forward_credit_kind: str,
    credit_centering: str,
    credit_normalize: bool,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = method.device
    features = features.to(device)
    labels = labels.to(device)
    batch_size = features.shape[0]
    n_selections = 1 + method.n_contexts * method.block_size
    feature_mask = torch.zeros_like(features, dtype=torch.bool, device=device)
    masked_features = torch.zeros_like(features, device=device)
    selection_mask = torch.zeros(
        (batch_size, n_selections),
        dtype=torch.bool,
        device=device,
    )

    log_probs: list[torch.Tensor] = []
    entropies: list[torch.Tensor] = []
    credit_terms: list[torch.Tensor] = []
    bc_losses: list[torch.Tensor] = []

    for _step in range(hard_budget):
        logits = method.actor(masked_features, feature_mask)
        logits = logits.masked_fill(selection_mask, -float("inf"))
        dist = Categorical(logits=logits)
        policy_log_probs = torch.log_softmax(logits, dim=-1)
        policy_log_probs = torch.nan_to_num(policy_log_probs, neginf=0.0)
        with torch.no_grad():
            acquisition_scores = method.selection_scores(
                masked_features,
                feature_mask,
                selection_mask,
                score_kind="acquisition",
            )
            credit_scores = (
                method.selection_scores(
                    masked_features,
                    feature_mask,
                    selection_mask,
                    score_kind=forward_credit_kind,
                )
                if str(method.score_variant).startswith("mc_shapley")
                else acquisition_scores
            )
            teacher_actions = acquisition_scores.argmax(dim=-1)
            target_probs = None
            if use_distillation:
                if bc_target_mode == "argmax":
                    target_probs = torch.zeros_like(acquisition_scores)
                    target_probs.scatter_(1, teacher_actions[:, None], 1.0)
                elif bc_target_mode == "soft":
                    target_logits = acquisition_scores / max(float(bc_temperature), 1e-6)
                    target_probs = torch.softmax(target_logits, dim=-1)
                    target_probs = torch.nan_to_num(target_probs, nan=0.0)
                else:
                    msg = "bc_target_mode must be 'soft' or 'argmax'."
                    raise ValueError(msg)
            if shuffle_credit:
                credit_scores = _shuffle_available_scores(credit_scores, selection_mask)
            if use_forward_credit:
                credit_scores = _transform_credit_scores(
                    credit_scores=credit_scores,
                    selection_mask=selection_mask,
                    policy_probs=dist.probs,
                    centering=credit_centering,
                    normalize=credit_normalize,
                )
        if target_probs is None:
            bc_losses.append(torch.zeros(batch_size, device=device))
        else:
            bc_losses.append(-(target_probs * policy_log_probs).sum(dim=-1))
        selections = teacher_actions if teacher_forcing else dist.sample()
        log_probs.append(dist.log_prob(selections))
        entropies.append(dist.entropy())
        with torch.no_grad():
            if use_forward_credit:
                selected_credit = credit_scores.gather(1, selections[:, None]).squeeze(1)
                selected_credit = torch.nan_to_num(selected_credit, neginf=0.0)
            else:
                selected_credit = torch.zeros(batch_size, device=device)
            credit_terms.append(selected_credit)
        masked_features, feature_mask, selection_mask = _unmask_cube_nm(
            features=features,
            feature_mask=feature_mask,
            selection_mask=selection_mask,
            selections=selections,
            n_contexts=method.n_contexts,
        )

    pred = method.predict(masked_features, feature_mask)
    true_class = labels.argmax(dim=-1)
    reward = (pred.argmax(dim=-1) == true_class).float()
    if use_group_advantage:
        group_adv = (reward - reward.mean()) / (reward.std(unbiased=False) + 1e-6)
    else:
        group_adv = torch.zeros_like(reward)
    logp = torch.stack(log_probs)
    entropy = torch.stack(entropies)
    credit = torch.stack(credit_terms)
    bc_loss = torch.stack(bc_losses).mean()
    advantage = group_adv.unsqueeze(0) + credit
    policy_loss = -(logp * advantage.detach()).mean()
    entropy_loss = -float(entropy_bonus) * entropy.mean()
    bc_scale = float(bc_weight) if use_distillation else 0.0
    loss = policy_loss + entropy_loss + bc_scale * bc_loss
    return loss, {
        "train_acc": float(reward.mean().detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "bc_loss": float(bc_loss.detach().cpu()),
        "entropy": float(entropy.mean().detach().cpu()),
        "credit": float(credit.mean().detach().cpu()),
    }


def _shuffle_available_scores(
    score_table: torch.Tensor,
    selection_mask: torch.Tensor,
) -> torch.Tensor:
    """Shuffle structural credit among currently available actions per row."""
    shuffled = score_table.clone()
    for row in range(score_table.shape[0]):
        available = torch.isfinite(score_table[row]) & (~selection_mask[row])
        idx = available.nonzero(as_tuple=False).flatten()
        if idx.numel() <= 1:
            continue
        perm = idx[torch.randperm(idx.numel(), device=score_table.device)]
        shuffled[row, idx] = score_table[row, perm]
    return shuffled


def _transform_credit_scores(
    *,
    credit_scores: torch.Tensor,
    selection_mask: torch.Tensor,
    policy_probs: torch.Tensor,
    centering: str,
    normalize: bool,
) -> torch.Tensor:
    """Optionally center/normalize structural credit over available actions."""
    transformed = credit_scores.clone()
    available = torch.isfinite(transformed) & (~selection_mask)
    finite_scores = torch.where(available, transformed, torch.zeros_like(transformed))
    counts = available.sum(dim=-1, keepdim=True).clamp_min(1)

    if centering == "none":
        center = torch.zeros_like(counts, dtype=transformed.dtype)
    elif centering == "mean":
        center = finite_scores.sum(dim=-1, keepdim=True) / counts
    elif centering == "policy":
        masked_probs = torch.where(available, policy_probs.detach(), torch.zeros_like(policy_probs))
        denom = masked_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        center = (masked_probs * finite_scores).sum(dim=-1, keepdim=True) / denom
    else:
        msg = "credit_centering must be one of 'none', 'mean', or 'policy'."
        raise ValueError(msg)

    transformed = torch.where(available, transformed - center, transformed)
    if normalize:
        centered = torch.where(available, transformed, torch.zeros_like(transformed))
        variance = (centered.pow(2).sum(dim=-1, keepdim=True) / counts).clamp_min(1e-6)
        transformed = torch.where(available, transformed / variance.sqrt(), transformed)
    return transformed


@hydra.main(
    version_base=None,
    config_path="../../extra/conf/scripts/train/saci_phi_cube_nm_rl",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    torch.set_float32_matmul_precision("medium")
    device = torch.device(cfg.device)
    if cfg.smoke_test:
        cfg.epochs = 2
        cfg.batch_size = min(int(cfg.batch_size), 32)

    if cfg.use_wandb:
        run = initialize_wandb_run(
            cfg=cast("dict[str, Any]", OmegaConf.to_container(cfg, resolve=True)),
            job_type="training",
            tags=["saci_phi_cube_nm_rl"],
        )
    else:
        run = None

    train_dataset, dataset_manifest = load_bundle(Path(cfg.train_dataset_bundle_path))
    train_dataset = cast("AFADataset", cast("object", train_dataset))
    dataset_config = getattr(train_dataset, "__dict__", {})
    n_contexts = int(dataset_config.get("n_contexts", cfg.unmasker.kwargs.n_contexts))
    mc_seed = int(cfg.seed if cfg.get("mc_seed", None) is None else cfg.get("mc_seed"))
    method = SaciPhiCubeNMRLActorAFAMethod(
        n_contexts=n_contexts,
        n_classes=int(train_dataset.label_shape.numel()),
        block_size=int(dataset_config.get("block_size", 10)),
        hard_budget=int(cfg.hard_budget),
        context_feature_std=float(dataset_config.get("context_feature_std", 0.1)),
        informative_feature_std=float(
            dataset_config.get("informative_feature_std", 0.1)
        ),
        non_informative_feature_mean=float(
            dataset_config.get("non_informative_feature_mean", 0.5)
        ),
        non_informative_feature_std=float(
            dataset_config.get("non_informative_feature_std", 0.3)
        ),
        forward_weight=float(cfg.forward_weight),
        score_variant=str(cfg.score_variant),
        mc_coalitions=int(cfg.get("mc_coalitions", 32)),
        mc_value_samples=int(cfg.get("mc_value_samples", 64)),
        mc_seed=mc_seed,
        mc_candidate_pool_size=cfg.get("mc_candidate_pool_size", None),
        mc_force_context_in_pool=bool(
            cfg.get("mc_force_context_in_pool", True)
        ),
        mc_candidate_pool_strategy=str(
            cfg.get("mc_candidate_pool_strategy", "proxy")
        ),
        mc_cache_path=cfg.get("mc_cache_path", None),
        mc_cache_read=bool(cfg.get("mc_cache_read", True)),
        mc_cache_write=bool(cfg.get("mc_cache_write", True)),
        hidden_units=tuple(int(x) for x in cfg.hidden_units),
        device=device,
    )
    optimizer = torch.optim.Adam(method.actor.parameters(), lr=float(cfg.lr))
    dataloader = DataLoader(
        train_dataset,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        drop_last=True,
    )

    for epoch in range(int(cfg.epochs)):
        rows = []
        for features, labels in dataloader:
            optimizer.zero_grad()
            loss, metrics = _rollout_loss(
                method=method,
                features=features,
                labels=labels,
                hard_budget=int(cfg.hard_budget),
                entropy_bonus=float(cfg.entropy_bonus),
                bc_weight=float(cfg.bc_weight),
                bc_temperature=float(cfg.bc_temperature),
                use_group_advantage=bool(cfg.use_group_advantage),
                use_forward_credit=bool(cfg.use_forward_credit),
                use_distillation=bool(cfg.use_distillation),
                shuffle_credit=bool(cfg.shuffle_credit),
                teacher_forcing=bool(cfg.get("teacher_forcing", False)),
                bc_target_mode=str(cfg.get("bc_target_mode", "soft")),
                forward_credit_kind=str(cfg.get("forward_credit_kind", "credit")),
                credit_centering=str(cfg.get("credit_centering", "none")),
                credit_normalize=bool(cfg.get("credit_normalize", False)),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(method.actor.parameters(), 5.0)
            optimizer.step()
            rows.append(metrics)
        if epoch == 0 or (epoch + 1) % 10 == 0 or epoch + 1 == int(cfg.epochs):
            mean_acc = sum(row["train_acc"] for row in rows) / max(len(rows), 1)
            mean_credit = sum(row["credit"] for row in rows) / max(len(rows), 1)
            mean_bc = sum(row["bc_loss"] for row in rows) / max(len(rows), 1)
            log.info(
                "epoch=%d train_acc=%.3f mean_credit=%.3f bc_loss=%.3f",
                epoch + 1,
                mean_acc,
                mean_credit,
                mean_bc,
            )

    save_bundle(
        obj=method.to(torch.device("cpu")),
        path=Path(cfg.save_path),
        metadata={
            "dataset_class_name": dataset_manifest["class_name"],
            "train_dataset_bundle_path": cfg.train_dataset_bundle_path,
            "seed": cfg.seed,
            "hard_budget": cfg.hard_budget,
            "forward_weight": cfg.forward_weight,
            "score_variant": cfg.score_variant,
            "mc_coalitions": cfg.get("mc_coalitions", 32),
            "mc_value_samples": cfg.get("mc_value_samples", 64),
            "mc_seed": mc_seed,
            "mc_candidate_pool_size": cfg.get("mc_candidate_pool_size", None),
            "mc_force_context_in_pool": cfg.get(
                "mc_force_context_in_pool", True
            ),
            "mc_candidate_pool_strategy": cfg.get(
                "mc_candidate_pool_strategy", "proxy"
            ),
            "mc_cache_path": cfg.get("mc_cache_path", None),
            "epochs": cfg.epochs,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "entropy_bonus": cfg.entropy_bonus,
            "bc_weight": cfg.bc_weight,
            "bc_temperature": cfg.bc_temperature,
            "use_group_advantage": cfg.use_group_advantage,
            "use_forward_credit": cfg.use_forward_credit,
            "use_distillation": cfg.use_distillation,
            "shuffle_credit": cfg.shuffle_credit,
            "teacher_forcing": cfg.get("teacher_forcing", False),
            "bc_target_mode": cfg.get("bc_target_mode", "soft"),
            "forward_credit_kind": cfg.get("forward_credit_kind", "credit"),
            "credit_centering": cfg.get("credit_centering", "none"),
            "credit_normalize": cfg.get("credit_normalize", False),
            "initializer_class_name": cfg.initializer.class_name,
            "unmasker_class_name": cfg.unmasker.class_name,
            "note": (
                "CUBE-NM AFABench SACI-Phi RL actor trained with "
                "group-relative final-accuracy advantage plus Forward-SACI "
                "state-action credit."
            ),
        },
    )
    log.info("SACI-Phi RL actor saved to %s", cfg.save_path)

    if run is not None:
        run.finish()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
