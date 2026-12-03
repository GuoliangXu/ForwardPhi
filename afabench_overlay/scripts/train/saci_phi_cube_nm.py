import gc
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import hydra
import torch
from omegaconf import DictConfig, OmegaConf

from afabench.common.bundle import load_bundle, save_bundle
from afabench.common.initializers.utils import get_afa_initializer_from_config
from afabench.common.saci_phi_methods import SaciPhiCubeNMAFAMethod
from afabench.common.unmaskers.utils import get_afa_unmasker_from_config
from afabench.common.utils import initialize_wandb_run, set_seed
from afabench.eval.eval import eval_afa_method

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from afabench.common.custom_types import AFADataset


def _cfg_get(cfg: DictConfig, key: str, default: Any = None) -> Any:  # noqa: ANN401
    return cfg[key] if key in cfg and cfg[key] is not None else default


@hydra.main(
    version_base=None,
    config_path="../../extra/conf/scripts/train/saci_phi_cube_nm",
    config_name="config",
)
def main(cfg: DictConfig) -> None:
    log.debug(cfg)
    set_seed(cfg.seed)
    torch.set_float32_matmul_precision("medium")

    if cfg.use_wandb:
        run = initialize_wandb_run(
            cfg=cast(
                "dict[str, Any]", OmegaConf.to_container(cfg, resolve=True)
            ),
            job_type="training",
            tags=["saci_phi_cube_nm"],
        )
    else:
        run = None

    train_dataset, dataset_manifest = load_bundle(
        Path(cfg.train_dataset_bundle_path),
    )
    train_dataset = cast("AFADataset", cast("object", train_dataset))
    assert len(train_dataset.label_shape) == 1, "Only 1D labels supported"

    dataset_config = getattr(train_dataset, "__dict__", {})
    n_contexts = int(dataset_config.get("n_contexts", cfg.unmasker.kwargs.n_contexts))
    method = SaciPhiCubeNMAFAMethod(
        n_contexts=n_contexts,
        n_classes=int(train_dataset.label_shape.numel()),
        block_size=int(dataset_config.get("block_size", 10)),
        hard_budget=_cfg_get(cfg, "hard_budget"),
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
        forward_weight=float(_cfg_get(cfg, "forward_weight", 1.0)),
        score_variant=str(_cfg_get(cfg, "score_variant", "forward")),
        mc_coalitions=int(_cfg_get(cfg, "mc_coalitions", 32)),
        mc_value_samples=int(_cfg_get(cfg, "mc_value_samples", 64)),
        mc_seed=int(_cfg_get(cfg, "mc_seed", cfg.seed)),
        mc_candidate_pool_size=_cfg_get(cfg, "mc_candidate_pool_size", None),
        mc_force_context_in_pool=bool(
            _cfg_get(cfg, "mc_force_context_in_pool", True)
        ),
        mc_candidate_pool_strategy=str(
            _cfg_get(cfg, "mc_candidate_pool_strategy", "proxy")
        ),
        mc_cache_path=_cfg_get(cfg, "mc_cache_path", None),
        mc_cache_read=bool(_cfg_get(cfg, "mc_cache_read", True)),
        mc_cache_write=bool(_cfg_get(cfg, "mc_cache_write", True)),
        device=torch.device(cfg.device),
    )

    initializer = get_afa_initializer_from_config(cfg.initializer)
    unmasker = get_afa_unmasker_from_config(cfg.unmasker)

    if cfg.smoke_test:
        log.info("Smoke test detected.")
        eval_afa_method(
            afa_action_fn=method.act,
            afa_unmask_fn=unmasker.unmask,
            n_selection_choices=unmasker.get_n_selections(
                train_dataset.feature_shape
            ),
            afa_initialize_fn=initializer.initialize,
            dataset=train_dataset,
            external_afa_predict_fn=None,
            builtin_afa_predict_fn=method.predict,
            only_n_samples=50,
            batch_size=10,
            selection_budget=cfg.hard_budget,
            selection_costs=unmasker.get_selection_costs(
                train_dataset.get_feature_acquisition_costs()
            ).tolist(),
        )

    save_bundle(
        obj=method,
        path=Path(cfg.save_path),
        metadata={
            "dataset_class_name": dataset_manifest["class_name"],
            "train_dataset_bundle_path": cfg.train_dataset_bundle_path,
            "seed": cfg.seed,
            "hard_budget": cfg.hard_budget,
            "forward_weight": cfg.forward_weight,
            "score_variant": _cfg_get(cfg, "score_variant", "forward"),
            "mc_coalitions": _cfg_get(cfg, "mc_coalitions", 32),
            "mc_value_samples": _cfg_get(cfg, "mc_value_samples", 64),
            "mc_seed": _cfg_get(cfg, "mc_seed", cfg.seed),
            "mc_candidate_pool_size": _cfg_get(cfg, "mc_candidate_pool_size", None),
            "mc_force_context_in_pool": _cfg_get(
                cfg, "mc_force_context_in_pool", True
            ),
            "mc_candidate_pool_strategy": _cfg_get(
                cfg, "mc_candidate_pool_strategy", "proxy"
            ),
            "mc_cache_path": _cfg_get(cfg, "mc_cache_path", None),
            "initializer_class_name": cfg.initializer.class_name,
            "unmasker_class_name": cfg.unmasker.class_name,
            "note": (
                "CUBE-NM AFABench method using the benchmark generative "
                "SCM and forward SACI-Phi action scoring."
            ),
        },
    )
    log.info("SACI-Phi CUBE-NM method saved to %s", cfg.save_path)

    if run is not None:
        run.finish()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


if __name__ == "__main__":
    main()
