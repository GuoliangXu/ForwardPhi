"""Learn tree-augmented naive Bayes models on tabular data."""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Hashable

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from saci.agents.base import BaseAgent  # noqa: E402
from saci.agents.forward_shapley import ForwardShapleyVOIAgent  # noqa: E402
from saci.agents.greedy_voi import GreedyVOIAgent  # noqa: E402
from saci.agents.random_agent import RandomAgent  # noqa: E402
from saci.agents.saci_agent import SACITabularAgent  # noqa: E402
from saci.envs.categorical_bn import CategoricalBN  # noqa: E402
from saci.inference.info_gain import expected_info_gain_query  # noqa: E402


DATA_ROOT = _REPO / "data" / "uci"


@dataclass(frozen=True)
class TabularDataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    citation: str
    split_groups: pd.Series | None = None
    heldout_groups: tuple[Hashable, ...] = ()
    split_protocol: str = "seeded_stratified_70_30"


@dataclass(frozen=True)
class EncodedSplit:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    feature_cards: dict[str, int]
    target_card: int


class StaticIGAgent(BaseAgent):
    """Static top-singleton-IG ordering computed at the empty state."""

    name = "static_ig"

    def __init__(self, bn, budget: int, seed: int = 0):
        super().__init__(bn, budget, seed)
        self.order = sorted(
            bn.observable,
            key=lambda v: float(expected_info_gain_query(bn, {}, v)),
            reverse=True,
        )

    def select_query(self, observations: dict[str, int], remaining_budget: int):
        for v in self.order:
            if v not in observations:
                return v
        return None


def _clean_name(name: str) -> str:
    text = re.sub(r"[^0-9A-Za-z_]+", "_", str(name).strip())
    text = re.sub(r"_+", "_", text).strip("_")
    if not text:
        text = "x"
    if text[0].isdigit():
        text = f"x_{text}"
    return text.lower()


def _dedupe_names(names: list[str]) -> list[str]:
    counts: dict[str, int] = {}
    out: list[str] = []
    for name in names:
        base = _clean_name(name)
        idx = counts.get(base, 0)
        counts[base] = idx + 1
        out.append(base if idx == 0 else f"{base}_{idx + 1}")
    return out


def _normalize_cell(x):
    if pd.isna(x):
        return np.nan
    if isinstance(x, str):
        y = x.strip().strip("'").strip('"').strip()
        y = y.replace("\t", "")
        if y in {"", "?", "nan", "NaN"}:
            return np.nan
        return y.lower()
    return x


def _parse_arff_table(path: Path) -> pd.DataFrame:
    attrs: list[str] = []
    rows: list[list[str]] = []
    in_data = False
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("%"):
                continue
            low = line.lower()
            if low.startswith("@attribute"):
                parts = line.split(maxsplit=2)
                if len(parts) >= 2:
                    attrs.append(_clean_name(parts[1]))
            elif low.startswith("@data"):
                in_data = True
            elif in_data:
                row = next(csv.reader([line]))
                if len(row) > len(attrs):
                    # The CKD ARFF has a few malformed lines with trailing
                    # commas or an empty field inserted before the class label.
                    # Drop empty cells first; otherwise keep the declared
                    # attributes and ignore surplus tokens.
                    compact = [x for x in row if str(x).strip() != ""]
                    row = compact if len(compact) >= len(attrs) else row
                    row = row[: len(attrs)]
                elif len(row) < len(attrs):
                    row = row + ["?"] * (len(attrs) - len(row))
                rows.append(row)
    if not attrs:
        raise ValueError(f"No ARFF attributes found in {path}")
    return pd.DataFrame(rows, columns=attrs)


def load_ckd() -> TabularDataset:
    path = (
        DATA_ROOT
        / "ckd_zip"
        / "Chronic_Kidney_Disease"
        / "chronic_kidney_disease_full.arff"
    )
    df = _parse_arff_table(path)
    if hasattr(df, "map"):
        df = df.map(_normalize_cell)
    else:
        df = df.applymap(_normalize_cell)
    target = "class"
    df = df.dropna(subset=[target]).reset_index(drop=True)
    y = df[target].astype(str).str.replace("notckd", "not_ckd", regex=False)
    X = df.drop(columns=[target])
    return TabularDataset(
        name="ckd",
        X=X,
        y=y,
        citation="Rubini et al. (2015), UCI Chronic Kidney Disease",
    )


def load_ctgs() -> TabularDataset:
    path = DATA_ROOT / "cardiotocography" / "CTG.xls"
    raw = pd.read_excel(path, sheet_name="Raw Data")
    raw = raw.dropna(how="all").reset_index(drop=True)
    raw.columns = [_clean_name(c) for c in raw.columns]
    # Use the 3-class fetal state target (N/S/P).  Remove IDs, dates, and
    # morphology label columns to avoid leaking the diagnosis.
    target = "nsp"
    drop_cols = {
        "filename",
        "date",
        "segfile",
        "class",
        "a",
        "b",
        "c",
        "d",
        "e",
        "ad",
        "de",
        "ld",
        "fs",
        "susp",
    }
    raw = raw.dropna(subset=[target])
    X = raw.drop(columns=[c for c in drop_cols | {target} if c in raw.columns])
    y = raw[target].astype(int).astype(str)
    return TabularDataset(
        name="ctgs",
        X=X,
        y=y,
        citation="Campos and Bernardes (2000), UCI Cardiotocography",
    )


def load_spambase() -> TabularDataset:
    data_path = DATA_ROOT / "spambase" / "spambase.data"
    names_path = DATA_ROOT / "spambase" / "spambase.names"
    feature_names: list[str] = []
    if names_path.exists():
        for line in names_path.read_text(
            encoding="utf-8", errors="ignore"
        ).splitlines():
            if ":" in line and not line.startswith("|"):
                feature_names.append(_clean_name(line.split(":", 1)[0]))
    if len(feature_names) != 57:
        feature_names = [f"x{i:02d}" for i in range(57)]
    feature_names = _dedupe_names(feature_names)
    df = pd.read_csv(data_path, header=None)
    df.columns = feature_names + ["spam"]
    X = df.drop(columns=["spam"])
    y = df["spam"].astype(int).astype(str)
    return TabularDataset(
        name="spambase",
        X=X,
        y=y,
        citation="Hopkins et al. (1999), UCI Spambase",
    )


def load_gas_sensor_drift() -> TabularDataset:
    root = DATA_ROOT / "gas_sensor_array_drift" / "Dataset"
    paths = [root / f"batch{i}.dat" for i in range(1, 11)]
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing Gas Sensor batches: {missing}")

    matrices = []
    labels = []
    batches = []
    for batch_id, path in enumerate(paths, start=1):
        matrix, target = load_svmlight_file(path, n_features=128)
        matrices.append(matrix.toarray())
        labels.append(target.astype(int))
        batches.extend([batch_id] * matrix.shape[0])

    values = np.vstack(matrices)
    X = pd.DataFrame(
        values,
        columns=[f"sensor_response_{idx:03d}" for idx in range(1, 129)],
    )
    y = pd.Series(np.concatenate(labels).astype(str), name="gas")
    split_groups = pd.Series(batches, name="batch")
    return TabularDataset(
        name="gas_sensor_drift",
        X=X,
        y=y,
        citation=(
            "Vergara et al. (2012), UCI Gas Sensor Array Drift Dataset, "
            "doi:10.24432/C5RP6W"
        ),
        split_groups=split_groups,
        heldout_groups=(9, 10),
        split_protocol="chronological_batches_1_8_train_9_10_test",
    )


LOADERS: dict[str, Callable[[], TabularDataset]] = {
    "ckd": load_ckd,
    "ctgs": load_ctgs,
    "gas_sensor_drift": load_gas_sensor_drift,
    "spambase": load_spambase,
}


def _is_numeric_column(s: pd.Series) -> bool:
    numeric = pd.to_numeric(s.map(_normalize_cell), errors="coerce")
    return float(numeric.notna().mean()) >= 0.8


def _dedupe_edges(edges: np.ndarray) -> np.ndarray:
    vals = sorted({float(x) for x in edges if np.isfinite(x)})
    if len(vals) < 2:
        return np.array([-np.inf, np.inf])
    vals[0] = -np.inf
    vals[-1] = np.inf
    out = [vals[0]]
    for v in vals[1:]:
        if v > out[-1]:
            out.append(v)
    if len(out) < 2:
        return np.array([-np.inf, np.inf])
    return np.asarray(out, dtype=float)


def encode_split(
    data: TabularDataset,
    seed: int,
    test_size: float,
    n_bins: int,
) -> EncodedSplit:
    y_raw = data.y.map(_normalize_cell).astype(str)
    y_classes = sorted(y_raw.unique())
    y_map = {v: i for i, v in enumerate(y_classes)}
    y_int = y_raw.map(y_map).astype(int)

    if data.split_groups is not None:
        if len(data.split_groups) != len(data.X):
            raise ValueError(
                f"{data.name}: split_groups length does not match the rows"
            )
        if not data.heldout_groups:
            raise ValueError(
                f"{data.name}: split_groups provided without heldout_groups"
            )
        test_mask = data.split_groups.isin(data.heldout_groups).to_numpy()
        if not np.any(test_mask) or np.all(test_mask):
            raise ValueError(f"{data.name}: fixed split has an empty partition")
        X_train_raw = data.X.loc[~test_mask]
        X_test_raw = data.X.loc[test_mask]
        y_train = y_int.loc[~test_mask]
        y_test = y_int.loc[test_mask]
    else:
        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            data.X,
            y_int,
            test_size=test_size,
            random_state=seed,
            stratify=y_int,
        )
    X_train_raw = X_train_raw.reset_index(drop=True)
    X_test_raw = X_test_raw.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)
    y_test = y_test.reset_index(drop=True)

    train_columns: dict[str, np.ndarray] = {}
    test_columns: dict[str, np.ndarray] = {}
    cards: dict[str, int] = {}
    used_names: set[str] = set()

    for original in data.X.columns:
        name = _clean_name(original)
        base = name
        suffix = 1
        while name in used_names:
            suffix += 1
            name = f"{base}_{suffix}"
        used_names.add(name)

        train_col = X_train_raw[original].map(_normalize_cell)
        test_col = X_test_raw[original].map(_normalize_cell)
        if _is_numeric_column(train_col):
            tr_num = pd.to_numeric(train_col, errors="coerce")
            te_num = pd.to_numeric(test_col, errors="coerce")
            non_missing = tr_num.dropna()
            if non_missing.nunique() <= 1:
                tr_enc = pd.Series(np.where(tr_num.isna(), 1, 0), index=tr_num.index)
                te_enc = pd.Series(np.where(te_num.isna(), 1, 0), index=te_num.index)
                card = 2
            else:
                qs = np.linspace(0.0, 1.0, n_bins + 1)
                edges = np.quantile(non_missing.to_numpy(dtype=float), qs)
                edges = _dedupe_edges(edges)
                tr_bins = pd.cut(tr_num, bins=edges, labels=False, include_lowest=True)
                te_bins = pd.cut(te_num, bins=edges, labels=False, include_lowest=True)
                n_real_bins = max(
                    int(np.nanmax(tr_bins)) + 1 if tr_bins.notna().any() else 1, 1
                )
                missing_code = n_real_bins
                tr_enc = tr_bins.fillna(missing_code).astype(int)
                te_enc = te_bins.fillna(missing_code).astype(int)
                card = n_real_bins + 1
        else:
            tr_cat = train_col.fillna("__missing__").astype(str)
            te_cat = test_col.fillna("__missing__").astype(str)
            cats = sorted(tr_cat.unique())
            if "__other__" not in cats:
                cats.append("__other__")
            cmap = {c: i for i, c in enumerate(cats)}
            tr_enc = tr_cat.map(cmap).astype(int)
            te_enc = te_cat.map(lambda x: cmap.get(x, cmap["__other__"])).astype(int)
            card = len(cats)

        train_columns[name] = tr_enc.to_numpy(dtype=int)
        test_columns[name] = te_enc.to_numpy(dtype=int)
        cards[name] = int(card)

    X_train = pd.DataFrame(train_columns)
    X_test = pd.DataFrame(test_columns)
    return EncodedSplit(
        X_train=X_train,
        y_train=y_train.astype(int),
        X_test=X_test,
        y_test=y_test.astype(int),
        feature_cards=cards,
        target_card=len(y_classes),
    )


def _mutual_information(
    x: np.ndarray, y: np.ndarray, x_card: int, y_card: int
) -> float:
    joint_index = x.astype(np.int64, copy=False) * y_card + y.astype(
        np.int64, copy=False
    )
    counts = (
        np.bincount(
            joint_index,
            minlength=x_card * y_card,
        )
        .reshape(x_card, y_card)
        .astype(float)
    )
    counts += 1e-9
    pxy = counts / counts.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    return float(np.sum(pxy * np.log2(pxy / (px @ py))))


def _conditional_mi(
    xi: np.ndarray,
    xj: np.ndarray,
    y: np.ndarray,
    xi_card: int,
    xj_card: int,
    y_card: int,
) -> float:
    joint_index = (
        y.astype(np.int64, copy=False) * xi_card + xi.astype(np.int64, copy=False)
    ) * xj_card + xj.astype(np.int64, copy=False)
    counts = (
        np.bincount(
            joint_index,
            minlength=y_card * xi_card * xj_card,
        )
        .reshape(y_card, xi_card, xj_card)
        .astype(float)
    )
    counts += 1e-9
    class_totals = counts.sum(axis=(1, 2))
    total = float(class_totals.sum())
    out = 0.0
    for cls in range(y_card):
        if class_totals[cls] <= 0.0:
            continue
        pxy = counts[cls] / class_totals[cls]
        px = pxy.sum(axis=1, keepdims=True)
        py = pxy.sum(axis=0, keepdims=True)
        out += (class_totals[cls] / total) * float(
            np.sum(pxy * np.log2(pxy / (px @ py)))
        )
    return out


def _learn_tan_tree(X: pd.DataFrame, y: pd.Series, cards: dict[str, int], y_card: int):
    features = list(X.columns)
    if not features:
        return None, {}
    root = max(
        features,
        key=lambda f: _mutual_information(
            X[f].to_numpy(), y.to_numpy(), cards[f], y_card
        ),
    )
    if len(features) == 1:
        return root, {}
    graph = nx.Graph()
    graph.add_nodes_from(features)
    yv = y.to_numpy()
    for i, fi in enumerate(features):
        xi = X[fi].to_numpy()
        for fj in features[i + 1 :]:
            score = _conditional_mi(
                xi,
                X[fj].to_numpy(),
                yv,
                cards[fi],
                cards[fj],
                y_card,
            )
            graph.add_edge(fi, fj, weight=score)
    tree = nx.maximum_spanning_tree(graph, weight="weight")
    parents: dict[str, str] = {}
    for parent, child in nx.bfs_edges(tree, root):
        parents[child] = parent
    return root, parents


def learn_tan_bn(split: EncodedSplit, alpha: float = 1.0) -> CategoricalBN:
    features = list(split.X_train.columns)
    root, feature_parent = _learn_tan_tree(
        split.X_train, split.y_train, split.feature_cards, split.target_card
    )
    graph = nx.DiGraph()
    graph.add_node("d")
    graph.add_nodes_from(features)
    for f in features:
        graph.add_edge("d", f)
    for child, parent in feature_parent.items():
        graph.add_edge(parent, child)
    order = ["d"] + [n for n in nx.topological_sort(graph) if n != "d"]

    parents: dict[str, list[str]] = {"d": []}
    cards = {"d": split.target_card, **split.feature_cards}
    cpds: dict[str, np.ndarray] = {}

    y = split.y_train.to_numpy(dtype=int)
    y_counts = np.bincount(y, minlength=split.target_card).astype(float) + alpha
    cpds["d"] = y_counts / y_counts.sum()

    for f in features:
        pa = ["d"]
        if f in feature_parent:
            pa.append(feature_parent[f])
        parents[f] = pa
        f_card = cards[f]
        if len(pa) == 1:
            counts = np.full((split.target_card, f_card), alpha, dtype=float)
            for yv, xv in zip(y, split.X_train[f].to_numpy(dtype=int)):
                counts[int(yv), int(xv)] += 1.0
            cpds[f] = counts / counts.sum(axis=-1, keepdims=True)
        else:
            p = feature_parent[f]
            p_card = cards[p]
            counts = np.full((split.target_card, p_card, f_card), alpha, dtype=float)
            for yv, pv, xv in zip(
                y,
                split.X_train[p].to_numpy(dtype=int),
                split.X_train[f].to_numpy(dtype=int),
            ):
                counts[int(yv), int(pv), int(xv)] += 1.0
            cpds[f] = counts / counts.sum(axis=-1, keepdims=True)

    # Reorder parent lists consistently with the topological order.  CPDs above
    # are stored as (d, parent_feature, feature) when a feature parent exists.
    bn = CategoricalBN(
        nodes=order,
        parents=parents,
        cardinalities=cards,
        cpds=cpds,
        target="d",
        observable=set(features),
    )
    bn._learned_structure = {  # type: ignore[attr-defined]
        "model": "tan",
        "root": root,
        "feature_parent": feature_parent,
    }
    return bn


def row_to_state(split: EncodedSplit, idx: int) -> dict[str, int]:
    row = split.X_test.iloc[idx]
    out = {c: int(row[c]) for c in split.X_test.columns}
    out["d"] = int(split.y_test.iloc[idx])
    return out


def evaluate_agent_on_split(
    agent_factory,
    bn: CategoricalBN,
    split: EncodedSplit,
    budget: int,
    n_trials: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(split.X_test)
    picks = rng.choice(n, size=n_trials, replace=n_trials > n)
    correct = 0
    q_count = 0
    for t, idx in enumerate(picks):
        ag = agent_factory(bn, budget, seed + t)
        ep = ag.run_episode(row_to_state(split, int(idx)))
        correct += int(ep["correct"])
        q_count += int(ep["n_queries"])
    return correct / n_trials, q_count / n_trials


def freeze_theta(agent: SACITabularAgent):
    n_actions = agent.n_actions
    theta_final = defaultdict(lambda: np.zeros(n_actions, dtype=float))
    for k, v in agent.theta.items():
        theta_final[k] = v.copy()
    return theta_final


def train_saci_phi_forward_actor(
    bn: CategoricalBN,
    budget: int,
    seed: int,
    args,
):
    from saci.algorithms.shapley_grpo import ForwardShapleyActorGRPOTrainer

    agent = SACITabularAgent(
        bn,
        budget,
        seed=seed,
        info_gain_scale=2.0,
        commit_bonus=1.0,
        min_commit_queries=budget,
    )
    trainer = ForwardShapleyActorGRPOTrainer(
        agent=agent,
        bn_factory=lambda _bn=bn: _bn,
        group_size=args.actor_group_size,
        lr=args.actor_lr,
        entropy_coef=args.actor_entropy_coef,
        n_rollouts=args.forward_rollouts,
        exhaustive_sets_max=args.forward_exhaustive_sets_max,
        future_aggregation=args.forward_future_aggregation,
        seed=seed,
        verbose_every=10**9,
    )
    t0 = time.time()
    trainer.train(args.actor_episodes)
    return freeze_theta(agent), time.time() - t0, len(agent.theta)


def t_critical_95(n: int) -> float:
    return {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}.get(n, 1.96)


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    summary = raw.groupby(["dataset", "method", "budget"], as_index=False).agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_std=("accuracy", "std"),
        accuracy_n=("accuracy", "count"),
        avg_queries_mean=("avg_queries", "mean"),
        train_seconds_mean=("train_seconds", "mean"),
        eval_seconds_mean=("eval_seconds", "mean"),
        n_states_mean=("n_states", "mean"),
        n_train=("n_train", "first"),
        n_test=("n_test", "first"),
        n_features=("n_features", "first"),
        target_card=("target_card", "first"),
        model=("model", "first"),
    )
    summary["accuracy_se"] = summary["accuracy_std"] / np.sqrt(summary["accuracy_n"])
    summary["accuracy_ci95"] = [
        t_critical_95(int(n)) * se
        for n, se in zip(summary["accuracy_n"], summary["accuracy_se"])
    ]
    base = summary.pivot_table(
        index=["dataset", "budget"],
        columns="method",
        values="accuracy_mean",
        aggfunc="first",
    )
    focal = (
        "saci_phi_forward_actor"
        if "saci_phi_forward_actor" in base.columns
        else "forward_saci_phi"
    )
    for baseline in ["greedy_voi", "static_ig", "random"]:
        if baseline in base.columns and focal in base.columns:
            delta = (base[focal] - base[baseline]).rename(f"delta_{baseline}")
            summary = summary.merge(
                delta.reset_index(), on=["dataset", "budget"], how="left"
            )
    return summary


def build_agent_factory(method: str, args):
    if method == "forward_saci_phi":
        return lambda bn, budget, seed: ForwardShapleyVOIAgent(
            bn,
            budget,
            seed=seed,
            n_rollouts=args.forward_rollouts,
            exhaustive_sets_max=args.forward_exhaustive_sets_max,
            candidate_top_k=args.forward_candidate_top_k,
            future_aggregation=args.forward_future_aggregation,
        )
    if method == "greedy_voi":
        return lambda bn, budget, seed: GreedyVOIAgent(bn, budget, seed=seed)
    if method == "static_ig":
        return lambda bn, budget, seed: StaticIGAgent(bn, budget, seed=seed)
    if method == "random":
        return lambda bn, budget, seed: RandomAgent(bn, budget, seed=seed)
    raise ValueError(f"Unknown method: {method}")


def trained_actor_factory(theta):
    def make_agent(bn, budget, seed):
        ag = SACITabularAgent(
            bn,
            budget,
            seed=seed,
            min_commit_queries=budget,
        )
        n_actions = ag.n_actions
        copied = defaultdict(lambda: np.zeros(n_actions, dtype=float))
        for k, v in theta.items():
            copied[k] = v.copy()
        ag.theta = copied
        ag._train_mode = False
        return ag

    return make_agent


def parse_csv_arg(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default="ckd,ctgs,spambase")
    parser.add_argument(
        "--methods",
        default="forward_saci_phi,greedy_voi,static_ig,random",
    )
    parser.add_argument("--budgets", default="5")
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--eval-trials", type=int, default=300)
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--n-bins", type=int, default=4)
    parser.add_argument("--forward-rollouts", type=int, default=4)
    parser.add_argument("--forward-exhaustive-sets-max", type=int, default=0)
    parser.add_argument("--forward-candidate-top-k", type=int, default=6)
    parser.add_argument(
        "--forward-future-aggregation",
        choices=["mean", "max"],
        default="max",
    )
    parser.add_argument("--actor-episodes", type=int, default=200)
    parser.add_argument("--actor-group-size", type=int, default=8)
    parser.add_argument("--actor-lr", type=float, default=0.3)
    parser.add_argument("--actor-entropy-coef", type=float, default=0.005)
    parser.add_argument(
        "--out-dir",
        default="results/saci_phi/forward_tabular_learned_bn",
    )
    args = parser.parse_args()

    datasets = parse_csv_arg(args.datasets)
    methods = parse_csv_arg(args.methods)
    budgets = [int(x) for x in parse_csv_arg(args.budgets)]
    out_dir = _REPO / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / "forward_tabular_learned_bn_raw.csv"
    summary_path = out_dir / "forward_tabular_learned_bn_summary.csv"

    rows: list[dict] = []
    for ds_name in datasets:
        if ds_name not in LOADERS:
            raise KeyError(f"Unknown dataset {ds_name}. Known: {sorted(LOADERS)}")
        data = LOADERS[ds_name]()
        print(
            f"\n=== {data.name} | n={len(data.X)} features={data.X.shape[1]} "
            f"target_classes={data.y.nunique()} ===",
            flush=True,
        )
        print(f"  source: {data.citation}", flush=True)
        for seed in range(args.seeds):
            split = encode_split(
                data, seed=seed, test_size=args.test_size, n_bins=args.n_bins
            )
            bn = learn_tan_bn(split)
            print(
                f"  seed={seed} train={len(split.X_train)} test={len(split.X_test)} "
                f"obs={len(bn.observable)} exact={bn._exact_inference}",
                flush=True,
            )
            for budget in budgets:
                budget = min(budget, len(bn.observable))
                for method in methods:
                    train_seconds = 0.0
                    n_states = np.nan
                    if method == "saci_phi_forward_actor":
                        theta, train_seconds, n_states = train_saci_phi_forward_actor(
                            bn,
                            budget,
                            seed=100_000 * seed + 10_000 * budget + 23,
                            args=args,
                        )
                        factory = trained_actor_factory(theta)
                    else:
                        factory = build_agent_factory(method, args)
                    t0 = time.time()
                    acc, avg_q = evaluate_agent_on_split(
                        factory,
                        bn,
                        split,
                        budget=budget,
                        n_trials=args.eval_trials,
                        seed=100_000 * seed + 10_000 * budget + 17,
                    )
                    elapsed = time.time() - t0
                    row = dict(
                        dataset=data.name,
                        method=method,
                        seed=seed,
                        budget=budget,
                        accuracy=acc,
                        avg_queries=avg_q,
                        eval_seconds=elapsed,
                        train_seconds=train_seconds,
                        n_states=n_states,
                        n_train=len(split.X_train),
                        n_test=len(split.X_test),
                        n_features=len(bn.observable),
                        target_card=bn.K,
                        model="tan",
                        split_protocol=data.split_protocol,
                        n_bins=args.n_bins,
                        forward_rollouts=(
                            args.forward_rollouts
                            if method in {"forward_saci_phi", "saci_phi_forward_actor"}
                            else 0
                        ),
                        forward_candidate_top_k=(
                            args.forward_candidate_top_k
                            if method == "forward_saci_phi"
                            else 0
                        ),
                    )
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(raw_path, index=False)
                    print(
                        f"    B={budget} {method:17s} acc={acc:.3f} "
                        f"q={avg_q:.1f} train={train_seconds:.1f}s "
                        f"eval={elapsed:.1f}s",
                        flush=True,
                    )

    raw = pd.DataFrame(rows)
    summary = summarize(raw)
    summary.to_csv(summary_path, index=False)

    cols = [
        "dataset",
        "budget",
        "method",
        "accuracy_mean",
        "accuracy_ci95",
        "delta_greedy_voi",
        "delta_static_ig",
        "delta_random",
        "train_seconds_mean",
        "eval_seconds_mean",
        "n_states_mean",
        "n_features",
        "target_card",
    ]
    cols = [c for c in cols if c in summary.columns]
    print("\nSummary:")
    print(summary[cols].to_string(index=False))
    print(f"\nSaved raw -> {raw_path}")
    print(f"Saved summary -> {summary_path}")


if __name__ == "__main__":
    main()
