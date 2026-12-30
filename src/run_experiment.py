"""Federated phishing detection experiment.

The experiment uses the public PhishingWebsites dataset from OpenML
(data_id=4534). Raw rows are partitioned across simulated clients. Clients
train locally and send only logistic-regression parameters to the server;
the server combines them with sample-weighted federated averaging (FedAvg).

Three settings are compared:
1. Centralized training on pooled training rows (privacy-unfriendly baseline)
2. FedAvg across non-IID clients
3. FedAvg with update clipping and Gaussian privacy noise

The noise setting is an empirical privacy-utility experiment. It is not, by
itself, a formal differential-privacy guarantee because this script does not
perform privacy accounting across rounds.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
DATA_HOME = ROOT / "data" / "openml"


@dataclass
class ExperimentConfig:
    clients: int = 5
    rounds: int = 20
    local_epochs: int = 3
    dirichlet_alpha: float = 0.5
    clip_norm: float = 1.0
    noise_sigma: float = 0.02
    seeds: tuple[int, ...] = (7, 21, 42)


def load_dataset() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load PhishingWebsites and map labels to legitimate=0, phishing=1."""
    dataset = fetch_openml(
        data_id=4534,
        as_frame=True,
        data_home=str(DATA_HOME),
        parser="auto",
    )
    frame = dataset.frame.copy()
    target_name = dataset.target_names[0] if dataset.target_names else "Result"
    y_raw = frame[target_name].astype(int).to_numpy()
    # In the source data, 1 means legitimate; 0 and -1 are suspicious/phishing.
    y = (y_raw != 1).astype(int)
    X_frame = frame.drop(columns=[target_name]).apply(pd.to_numeric, errors="coerce")
    X_frame = X_frame.fillna(X_frame.median(numeric_only=True))
    return X_frame.to_numpy(dtype=float), y, list(X_frame.columns)


def make_model(seed: int) -> SGDClassifier:
    return SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=1e-4,
        learning_rate="constant",
        eta0=0.05,
        random_state=seed,
        average=False,
    )


def initialise_model(n_features: int, seed: int) -> SGDClassifier:
    model = make_model(seed)
    model.classes_ = np.array([0, 1])
    model.coef_ = np.zeros((1, n_features), dtype=float)
    model.intercept_ = np.zeros(1, dtype=float)
    model.n_features_in_ = n_features
    return model


def copy_parameters(model: SGDClassifier) -> tuple[np.ndarray, np.ndarray]:
    return model.coef_.copy(), model.intercept_.copy()


def set_parameters(
    model: SGDClassifier, coef: np.ndarray, intercept: np.ndarray
) -> SGDClassifier:
    model.coef_ = coef.copy()
    model.intercept_ = intercept.copy()
    model.classes_ = np.array([0, 1])
    model.n_features_in_ = coef.shape[1]
    return model


def metrics(model: SGDClassifier, X: np.ndarray, y: np.ndarray) -> dict[str, float]:
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
    }


def dirichlet_partition(
    y: np.ndarray, clients: int, alpha: float, seed: int
) -> list[np.ndarray]:
    """Create a non-IID client partition, class by class."""
    rng = np.random.default_rng(seed)
    client_indices: list[list[int]] = [[] for _ in range(clients)]

    for label in np.unique(y):
        indices = np.where(y == label)[0]
        rng.shuffle(indices)
        proportions = rng.dirichlet([alpha] * clients)
        cut_points = (np.cumsum(proportions)[:-1] * len(indices)).astype(int)
        for client_id, split in enumerate(np.split(indices, cut_points)):
            client_indices[client_id].extend(split.tolist())

    partitions = []
    for indices in client_indices:
        array = np.array(indices, dtype=int)
        rng.shuffle(array)
        partitions.append(array)
    return partitions


def train_centralized(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: ExperimentConfig,
    seed: int,
) -> tuple[dict[str, float], float]:
    start = time.perf_counter()
    model = initialise_model(X_train.shape[1], seed)
    total_epochs = config.rounds * config.local_epochs
    rng = np.random.default_rng(seed)
    for _ in range(total_epochs):
        order = rng.permutation(len(y_train))
        model.partial_fit(X_train[order], y_train[order], classes=np.array([0, 1]))
    return metrics(model, X_test, y_test), time.perf_counter() - start


def train_federated(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: ExperimentConfig,
    seed: int,
    privacy_noise: bool,
) -> tuple[dict[str, float], list[dict[str, float | int]], float, int]:
    start = time.perf_counter()
    partitions = dirichlet_partition(
        y_train, config.clients, config.dirichlet_alpha, seed
    )
    global_model = initialise_model(X_train.shape[1], seed)
    history: list[dict[str, float | int]] = []
    rng = np.random.default_rng(seed + 10_000)

    # One upload and one download of float64 parameters per client per round.
    parameter_count = X_train.shape[1] + 1
    communication_bytes = 2 * config.clients * config.rounds * parameter_count * 8

    for round_number in range(1, config.rounds + 1):
        global_coef, global_intercept = copy_parameters(global_model)
        weighted_coef = np.zeros_like(global_coef)
        weighted_intercept = np.zeros_like(global_intercept)
        total_samples = 0

        for client_id, indices in enumerate(partitions):
            if len(indices) == 0:
                continue
            client_model = initialise_model(X_train.shape[1], seed + client_id)
            set_parameters(client_model, global_coef, global_intercept)
            client_rng = np.random.default_rng(seed + round_number * 100 + client_id)
            for _ in range(config.local_epochs):
                order = client_rng.permutation(indices)
                client_model.partial_fit(
                    X_train[order], y_train[order], classes=np.array([0, 1])
                )

            client_coef, client_intercept = copy_parameters(client_model)
            if privacy_noise:
                update = np.concatenate(
                    [(client_coef - global_coef).ravel(), client_intercept - global_intercept]
                )
                update_norm = np.linalg.norm(update)
                if update_norm > config.clip_norm:
                    update *= config.clip_norm / update_norm
                update += rng.normal(0.0, config.noise_sigma, size=update.shape)
                client_coef = global_coef + update[:-1].reshape(global_coef.shape)
                client_intercept = global_intercept + update[-1:]

            weight = len(indices)
            weighted_coef += client_coef * weight
            weighted_intercept += client_intercept * weight
            total_samples += weight

        set_parameters(
            global_model,
            weighted_coef / total_samples,
            weighted_intercept / total_samples,
        )
        round_metrics = metrics(global_model, X_test, y_test)
        history.append({"round": round_number, **round_metrics})

    return metrics(global_model, X_test, y_test), history, time.perf_counter() - start, communication_bytes


def summarise(rows: list[dict[str, float | str]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    metric_columns = ["accuracy", "precision", "recall", "f1", "roc_auc", "seconds"]
    summary = frame.groupby("method")[metric_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def save_chart(history: pd.DataFrame) -> None:
    averaged = history.groupby(["method", "round"], as_index=False)["f1"].mean()
    plt.figure(figsize=(8, 4.8))
    for method, group in averaged.groupby("method"):
        plt.plot(group["round"], group["f1"], marker="o", linewidth=2, label=method)
    plt.xlabel("Communication round")
    plt.ylabel("Test F1 score")
    plt.title("Federated phishing detection: F1 by round")
    plt.ylim(0.75, 1.0)
    plt.grid(alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "f1_by_round.svg", format="svg")
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--local-epochs", type=int, default=3)
    parser.add_argument("--noise-sigma", type=float, default=0.02)
    args = parser.parse_args()

    config = ExperimentConfig(
        clients=args.clients,
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        noise_sigma=args.noise_sigma,
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X, y, feature_names = load_dataset()
    rows: list[dict[str, float | str]] = []
    histories: list[pd.DataFrame] = []
    communication_bytes = 0
    split_sizes: dict[str, int] = {}

    for seed in config.seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=seed, stratify=y
        )
        split_sizes = {"train": int(len(y_train)), "test": int(len(y_test))}
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        centralized_metrics, centralized_seconds = train_centralized(
            X_train, y_train, X_test, y_test, config, seed
        )
        rows.append(
            {
                "method": "Centralized",
                "seed": seed,
                "seconds": centralized_seconds,
                **centralized_metrics,
            }
        )

        for method, privacy_noise in [
            ("FedAvg", False),
            ("FedAvg + clipping/noise", True),
        ]:
            result, history, seconds, bytes_sent = train_federated(
                X_train, y_train, X_test, y_test, config, seed, privacy_noise
            )
            communication_bytes = bytes_sent
            rows.append(
                {"method": method, "seed": seed, "seconds": seconds, **result}
            )
            history_frame = pd.DataFrame(history)
            history_frame["method"] = method
            history_frame["seed"] = seed
            histories.append(history_frame)

    per_seed = pd.DataFrame(rows)
    summary = summarise(rows)
    history = pd.concat(histories, ignore_index=True)

    per_seed.to_csv(RESULTS_DIR / "metrics_by_seed.csv", index=False)
    summary.to_csv(RESULTS_DIR / "metrics_summary.csv", index=False)
    history.to_csv(RESULTS_DIR / "round_history.csv", index=False)
    save_chart(history)

    metadata = {
        "dataset": "OpenML PhishingWebsites (data_id=4534)",
        "dataset_url": "https://www.openml.org/d/4534",
        "rows": int(len(y)),
        "features": int(X.shape[1]),
        "feature_names": feature_names,
        "class_balance_phishing_fraction": float(y.mean()),
        "split_sizes": split_sizes,
        "config": asdict(config),
        "estimated_federated_communication_bytes": int(communication_bytes),
        "privacy_note": (
            "Clipping plus Gaussian noise is evaluated empirically; no formal "
            "differential-privacy epsilon is claimed."
        ),
    }
    (RESULTS_DIR / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
