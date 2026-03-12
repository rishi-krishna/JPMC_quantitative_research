from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


TARGET_COL = "default"
BASE_FEATURES = [
    "credit_lines_outstanding",
    "loan_amt_outstanding",
    "total_debt_outstanding",
    "income",
    "years_employed",
    "fico_score",
]


def _find_loan_csv() -> Path:
    candidates = [
        Path("Task 3 and 4_Loan_Data.csv"),
        Path(r"C:\Users\rishi\Downloads\Task 3 and 4_Loan_Data.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find 'Task 3 and 4_Loan_Data.csv'.")


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def _add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    income_safe = np.where(out["income"].to_numpy(dtype=float) <= 0, 1.0, out["income"])
    out["debt_to_income"] = out["total_debt_outstanding"].to_numpy(dtype=float) / income_safe
    out["loan_to_income"] = out["loan_amt_outstanding"].to_numpy(dtype=float) / income_safe
    return out


def _feature_columns() -> List[str]:
    return BASE_FEATURES + ["debt_to_income", "loan_to_income"]


def _prepare_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    for col in BASE_FEATURES:
        if col not in df.columns:
            raise ValueError(f"Missing required feature column: {col}")
    enriched = _add_engineered_features(df)
    return enriched[_feature_columns()].astype(float)


def _train_test_split(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be between 0 and 1.")
    rng = np.random.default_rng(random_state)
    idx = np.arange(len(df))
    rng.shuffle(idx)
    cut = int(len(df) * (1.0 - test_size))
    train_idx = idx[:cut]
    test_idx = idx[cut:]
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def _roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y_true = y_true.astype(int)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranked = pd.Series(y_prob).rank(method="average").to_numpy(dtype=float)
    rank_sum_pos = float(ranked[y_true == 1].sum())
    auc = (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def _classification_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    accuracy = float((y_pred == y_true).mean())

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    brier = float(np.mean((y_prob - y_true) ** 2))
    auc = _roc_auc_score(y_true, y_prob)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "brier": brier,
        "auc": auc,
    }


@dataclass
class LogisticPDModel:
    feature_names: List[str]
    means: np.ndarray
    stds: np.ndarray
    weights: np.ndarray
    bias: float

    def _to_model_features(self, loan: Dict[str, float]) -> np.ndarray:
        row = pd.DataFrame([loan])
        x_df = _prepare_feature_matrix(row)
        x = x_df[self.feature_names].to_numpy(dtype=float)
        x_scaled = (x - self.means) / self.stds
        return x_scaled

    def predict_pd(self, loan: Dict[str, float]) -> float:
        x_scaled = self._to_model_features(loan)
        score = x_scaled @ self.weights + self.bias
        prob = _sigmoid(score)
        return float(prob[0])

    def expected_loss(
        self,
        loan: Dict[str, float],
        recovery_rate: float = 0.10,
        exposure_at_default: float | None = None,
    ) -> float:
        if not 0.0 <= recovery_rate <= 1.0:
            raise ValueError("recovery_rate must be between 0 and 1.")
        pd_hat = self.predict_pd(loan)
        lgd = 1.0 - recovery_rate
        ead = (
            float(exposure_at_default)
            if exposure_at_default is not None
            else float(loan["loan_amt_outstanding"])
        )
        if ead < 0:
            raise ValueError("exposure_at_default must be non-negative.")
        return float(pd_hat * lgd * ead)


def train_pd_model(
    df: pd.DataFrame,
    epochs: int = 3000,
    learning_rate: float = 0.05,
    l2_penalty: float = 1e-3,
) -> LogisticPDModel:
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' not present in dataset.")
    if epochs <= 0:
        raise ValueError("epochs must be positive.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if l2_penalty < 0:
        raise ValueError("l2_penalty cannot be negative.")

    x_df = _prepare_feature_matrix(df)
    y = df[TARGET_COL].to_numpy(dtype=float)
    x = x_df.to_numpy(dtype=float)

    means = x.mean(axis=0)
    stds = x.std(axis=0)
    stds = np.where(stds == 0, 1.0, stds)
    x_scaled = (x - means) / stds

    n, d = x_scaled.shape
    w = np.zeros(d, dtype=float)
    b = 0.0

    for _ in range(epochs):
        logits = x_scaled @ w + b
        p = _sigmoid(logits)

        grad_w = (x_scaled.T @ (p - y)) / n + l2_penalty * w
        grad_b = float(np.mean(p - y))

        w -= learning_rate * grad_w
        b -= learning_rate * grad_b

    return LogisticPDModel(
        feature_names=list(x_df.columns),
        means=means,
        stds=stds,
        weights=w,
        bias=b,
    )


def expected_loss_for_loan(
    model: LogisticPDModel,
    loan_properties: Dict[str, float],
    recovery_rate: float = 0.10,
    exposure_at_default: float | None = None,
) -> float:
    return model.expected_loss(
        loan=loan_properties,
        recovery_rate=recovery_rate,
        exposure_at_default=exposure_at_default,
    )


def run_demo() -> None:
    csv_path = _find_loan_csv()
    df = pd.read_csv(csv_path)

    train_df, test_df = _train_test_split(df, test_size=0.2, random_state=42)
    model = train_pd_model(train_df)

    x_test = _prepare_feature_matrix(test_df).to_numpy(dtype=float)
    x_test_scaled = (x_test - model.means) / model.stds
    p_test = _sigmoid(x_test_scaled @ model.weights + model.bias)
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    metrics = _classification_metrics(y_test, p_test)

    print(f"Using data: {csv_path}")
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    sample_loan_1 = {
        "credit_lines_outstanding": 2,
        "loan_amt_outstanding": 4500.0,
        "total_debt_outstanding": 9000.0,
        "income": 52000.0,
        "years_employed": 4,
        "fico_score": 640,
    }
    sample_loan_2 = {
        "credit_lines_outstanding": 5,
        "loan_amt_outstanding": 12000.0,
        "total_debt_outstanding": 22000.0,
        "income": 38000.0,
        "years_employed": 1,
        "fico_score": 560,
    }

    pd_1 = model.predict_pd(sample_loan_1)
    el_1 = expected_loss_for_loan(model, sample_loan_1, recovery_rate=0.10)
    pd_2 = model.predict_pd(sample_loan_2)
    el_2 = expected_loss_for_loan(model, sample_loan_2, recovery_rate=0.10)

    print("\nSample predictions:")
    print(f"  Loan 1 PD: {pd_1:.4f}, Expected Loss: {el_1:,.2f}")
    print(f"  Loan 2 PD: {pd_2:.4f}, Expected Loss: {el_2:,.2f}")


def run_basic_tests() -> None:
    csv_path = _find_loan_csv()
    df = pd.read_csv(csv_path)
    model = train_pd_model(df)

    sample_loan = {
        "credit_lines_outstanding": 1,
        "loan_amt_outstanding": 5000.0,
        "total_debt_outstanding": 7000.0,
        "income": 60000.0,
        "years_employed": 5,
        "fico_score": 680,
    }
    pd_hat = model.predict_pd(sample_loan)
    assert 0.0 <= pd_hat <= 1.0

    el = model.expected_loss(sample_loan, recovery_rate=0.10)
    assert el >= 0.0

    failed = False
    try:
        model.expected_loss(sample_loan, recovery_rate=1.5)
    except ValueError:
        failed = True
    assert failed

    print("Basic tests passed.")


if __name__ == "__main__":
    run_basic_tests()
    run_demo()
