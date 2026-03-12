from __future__ import annotations

import bisect
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Literal

import numpy as np
import pandas as pd


Objective = Literal["log_likelihood", "mse"]


def _find_loan_csv() -> Path:
    candidates = [
        Path("Task 3 and 4_Loan_Data.csv"),
        Path(r"C:\Users\rishi\Downloads\Task 3 and 4_Loan_Data.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find 'Task 3 and 4_Loan_Data.csv'.")


@dataclass
class FicoBucket:
    bucket_index: int  # 0-based, low FICO to high FICO
    rating: int  # lower is better
    fico_min: int
    fico_max: int
    count: int
    defaults: int
    pd: float


@dataclass
class FicoRatingModel:
    n_buckets: int
    objective: Objective
    buckets: List[FicoBucket]

    def _bucket_index(self, fico_score: int | float) -> int:
        upper_bounds = [b.fico_max for b in self.buckets]
        idx = bisect.bisect_left(upper_bounds, int(fico_score))
        if idx < 0:
            return 0
        if idx >= len(self.buckets):
            return len(self.buckets) - 1
        return idx

    def map_fico_to_rating(self, fico_score: int | float) -> int:
        return self.buckets[self._bucket_index(fico_score)].rating

    def predict_pd(self, fico_score: int | float) -> float:
        return self.buckets[self._bucket_index(fico_score)].pd

    def rating_map(self) -> pd.DataFrame:
        rows = []
        for b in self.buckets:
            rows.append(
                {
                    "rating": b.rating,
                    "bucket_index": b.bucket_index,
                    "fico_min": b.fico_min,
                    "fico_max": b.fico_max,
                    "count": b.count,
                    "defaults": b.defaults,
                    "pd": b.pd,
                }
            )
        # Sort by rating so 1 (best) appears first.
        return pd.DataFrame(rows).sort_values("rating").reset_index(drop=True)


def _aggregate_fico(df: pd.DataFrame, score_col: str, default_col: str) -> pd.DataFrame:
    if score_col not in df.columns:
        raise ValueError(f"Missing score column: {score_col}")
    if default_col not in df.columns:
        raise ValueError(f"Missing default column: {default_col}")

    out = (
        df.groupby(score_col, as_index=False)[default_col]
        .agg(count="count", defaults="sum")
        .sort_values(score_col)
        .reset_index(drop=True)
    )
    out[score_col] = out[score_col].astype(int)
    out["count"] = out["count"].astype(float)
    out["defaults"] = out["defaults"].astype(float)
    return out


def _fit_buckets_dp(
    scores: np.ndarray,
    counts: np.ndarray,
    defaults: np.ndarray,
    n_buckets: int,
    objective: Objective,
    smoothing: float,
    min_bucket_count: int,
) -> List[tuple[int, int]]:
    m = len(scores)
    if n_buckets > m:
        raise ValueError(
            f"n_buckets ({n_buckets}) cannot exceed unique FICO values ({m})."
        )
    if smoothing <= 0:
        raise ValueError("smoothing must be positive.")
    if min_bucket_count <= 0:
        raise ValueError("min_bucket_count must be positive.")

    total_count = int(counts.sum())
    if n_buckets * min_bucket_count > total_count:
        raise ValueError(
            "Infeasible constraints: n_buckets * min_bucket_count exceeds total records."
        )

    prefix_n = np.concatenate([[0.0], np.cumsum(counts)])
    prefix_k = np.concatenate([[0.0], np.cumsum(defaults)])

    if objective == "mse":
        w = counts
        wx = counts * scores
        wx2 = counts * (scores**2)
        prefix_w = np.concatenate([[0.0], np.cumsum(w)])
        prefix_wx = np.concatenate([[0.0], np.cumsum(wx)])
        prefix_wx2 = np.concatenate([[0.0], np.cumsum(wx2)])
    elif objective != "log_likelihood":
        raise ValueError("objective must be either 'log_likelihood' or 'mse'.")

    seg_score = np.full((m, m), -np.inf, dtype=float)

    for i in range(m):
        for j in range(i, m):
            n = prefix_n[j + 1] - prefix_n[i]
            if n <= 0:
                continue
            if n < min_bucket_count:
                continue

            if objective == "log_likelihood":
                k = prefix_k[j + 1] - prefix_k[i]
                p = (k + smoothing) / (n + 2.0 * smoothing)
                val = k * np.log(p) + (n - k) * np.log(1.0 - p)
                seg_score[i, j] = float(val)
            else:
                w = prefix_w[j + 1] - prefix_w[i]
                s1 = prefix_wx[j + 1] - prefix_wx[i]
                s2 = prefix_wx2[j + 1] - prefix_wx2[i]
                mean = s1 / w
                sse = s2 - 2.0 * mean * s1 + (mean**2) * w
                seg_score[i, j] = float(-sse)

    dp = np.full((n_buckets + 1, m + 1), -np.inf, dtype=float)
    prev = np.full((n_buckets + 1, m + 1), -1, dtype=int)
    dp[0, 0] = 0.0

    for b in range(1, n_buckets + 1):
        for j in range(b, m + 1):
            best_val = -np.inf
            best_i = -1
            for i in range(b - 1, j):
                cand = dp[b - 1, i] + seg_score[i, j - 1]
                if cand > best_val:
                    best_val = cand
                    best_i = i
            dp[b, j] = best_val
            prev[b, j] = best_i

    if not np.isfinite(dp[n_buckets, m]):
        raise RuntimeError("Dynamic programming failed to find a valid bucket partition.")

    ranges: List[tuple[int, int]] = []
    j = m
    for b in range(n_buckets, 0, -1):
        i = int(prev[b, j])
        ranges.append((i, j - 1))
        j = i
    ranges.reverse()
    return ranges


def fit_fico_rating_model(
    df: pd.DataFrame,
    n_buckets: int,
    score_col: str = "fico_score",
    default_col: str = "default",
    objective: Objective = "log_likelihood",
    smoothing: float = 0.5,
    min_bucket_count: int = 1,
) -> FicoRatingModel:
    if n_buckets <= 1:
        raise ValueError("n_buckets must be at least 2.")

    agg = _aggregate_fico(df, score_col=score_col, default_col=default_col)
    scores = agg[score_col].to_numpy(dtype=int)
    counts = agg["count"].to_numpy(dtype=float)
    defaults = agg["defaults"].to_numpy(dtype=float)

    ranges = _fit_buckets_dp(
        scores=scores,
        counts=counts,
        defaults=defaults,
        n_buckets=n_buckets,
        objective=objective,
        smoothing=smoothing,
        min_bucket_count=min_bucket_count,
    )

    prefix_n = np.concatenate([[0.0], np.cumsum(counts)])
    prefix_k = np.concatenate([[0.0], np.cumsum(defaults)])

    buckets: List[FicoBucket] = []
    for idx, (i, j) in enumerate(ranges):
        n = int(prefix_n[j + 1] - prefix_n[i])
        k = int(prefix_k[j + 1] - prefix_k[i])
        p = float((k + smoothing) / (n + 2.0 * smoothing))
        rating = n_buckets - idx  # lower rating means better credit (higher FICO)
        buckets.append(
            FicoBucket(
                bucket_index=idx,
                rating=rating,
                fico_min=int(scores[i]),
                fico_max=int(scores[j]),
                count=n,
                defaults=k,
                pd=p,
            )
        )

    return FicoRatingModel(n_buckets=n_buckets, objective=objective, buckets=buckets)


def map_fico_to_rating(fico_score: int | float, model: FicoRatingModel) -> int:
    return model.map_fico_to_rating(fico_score)


def run_basic_tests() -> None:
    csv_path = _find_loan_csv()
    df = pd.read_csv(csv_path)

    model_ll = fit_fico_rating_model(
        df, n_buckets=10, objective="log_likelihood", min_bucket_count=50
    )
    model_mse = fit_fico_rating_model(df, n_buckets=10, objective="mse", min_bucket_count=50)

    assert len(model_ll.buckets) == 10
    assert len(model_mse.buckets) == 10

    # Lower rating should correspond to better score.
    rating_low_fico = model_ll.map_fico_to_rating(450)
    rating_high_fico = model_ll.map_fico_to_rating(800)
    assert rating_high_fico < rating_low_fico

    # PD should be in [0, 1].
    for fico in [430, 520, 610, 700, 820]:
        pd_hat = model_ll.predict_pd(fico)
        assert 0.0 <= pd_hat <= 1.0

    # Bucket sizes should respect the configured minimum.
    assert all(b.count >= 50 for b in model_ll.buckets)

    # Mapping should be stable outside observed range.
    _ = model_ll.map_fico_to_rating(200)
    _ = model_ll.map_fico_to_rating(900)

    print("Basic tests passed.")


def run_demo() -> None:
    csv_path = _find_loan_csv()
    df = pd.read_csv(csv_path)

    model = fit_fico_rating_model(
        df, n_buckets=10, objective="log_likelihood", min_bucket_count=200
    )
    rating_df = model.rating_map()

    print(f"Using data: {csv_path}")
    print(f"Objective: {model.objective}, Buckets: {model.n_buckets}")
    print("\nRating map (1 is best):")
    print(rating_df.to_string(index=False))

    sample_fico = [450, 550, 650, 750, 820]
    print("\nSample mappings:")
    for fico in sample_fico:
        print(
            f"  FICO {fico}: rating={model.map_fico_to_rating(fico)}, "
            f"pd={model.predict_pd(fico):.4f}"
        )


if __name__ == "__main__":
    run_basic_tests()
    run_demo()
