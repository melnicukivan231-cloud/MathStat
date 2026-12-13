"""
Практична робота № 7-8: Формула повної ймовірності та формула Байєса
в ймовірнісній класифікації та діагностиці програмних систем.
Блок 3: Наївний байєсівський класифікатор (Naive Bayes Classifier) для Spam / Ham.

Параметри моделі:
    P(Spam) = 0.30, P(Ham) = 0.70
    Ознаки: w1 = «free», w2 = «click»
    P(w1|Spam) = 0.80, P(w2|Spam) = 0.60
    P(w1|Ham)  = 0.05, P(w2|Ham)  = 0.10
    Тестова вибірка: N = 10 000 повідомлень.

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SEED = 42
N_MESSAGES = 10_000

P_SPAM = 0.30
P_HAM = 0.70
LIKELIHOOD_SPAM = (0.80, 0.60)
LIKELIHOOD_HAM = (0.05, 0.10)


def posterior_scores(x1: int, x2: int) -> Tuple[float, float]:
    """Обчислює ненормовані апостеріорні оцінки для класів Spam та Ham."""
    p_x_spam = (
        (LIKELIHOOD_SPAM[0] if x1 else 1.0 - LIKELIHOOD_SPAM[0])
        * (LIKELIHOOD_SPAM[1] if x2 else 1.0 - LIKELIHOOD_SPAM[1])
    )
    p_x_ham = (
        (LIKELIHOOD_HAM[0] if x1 else 1.0 - LIKELIHOOD_HAM[0])
        * (LIKELIHOOD_HAM[1] if x2 else 1.0 - LIKELIHOOD_HAM[1])
    )
    return P_SPAM * p_x_spam, P_HAM * p_x_ham


def predict_class(x1: int, x2: int) -> str:
    """Класифікує повідомлення X = (x1, x2) за правилом MAP."""
    score_spam, score_ham = posterior_scores(x1, x2)
    return "Spam" if score_spam >= score_ham else "Ham"


def compute_metrics(tp: int, fp: int, tn: int, fn: int) -> Dict[str, float]:
    """Обчислює Accuracy, Precision, Recall та F1-score."""
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
    }


def theoretical_metrics() -> Dict[str, float]:
    """Обчислює точні байєсівські метрики за всіма 4 комбінаціями ознак."""
    tp = fp = tn = fn = 0.0
    for x1 in (0, 1):
        for x2 in (0, 1):
            s_spam, s_ham = posterior_scores(x1, x2)
            pred = predict_class(x1, x2)
            if pred == "Spam":
                tp += s_spam
                fp += s_ham
            else:
                fn += s_spam
                tn += s_ham
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return {
        "Accuracy": tp + tn,
        "Precision": precision,
        "Recall": recall,
        "F1": 2.0 * precision * recall / (precision + recall),
    }


def simulate_naive_bayes(
    n_messages: int = N_MESSAGES,
    seed: int = SEED,
) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Генерує N повідомлень, класифікує їх Naive Bayes і формує Confusion Matrix."""
    rng = random.Random(seed)
    tp = fp = tn = fn = 0

    for _ in range(n_messages):
        is_spam = rng.random() < P_SPAM
        probs = LIKELIHOOD_SPAM if is_spam else LIKELIHOOD_HAM
        x1 = 1 if rng.random() < probs[0] else 0
        x2 = 1 if rng.random() < probs[1] else 0

        pred_spam = predict_class(x1, x2) == "Spam"
        if is_spam and pred_spam:
            tp += 1
        elif (not is_spam) and pred_spam:
            fp += 1
        elif (not is_spam) and (not pred_spam):
            tn += 1
        else:
            fn += 1

    cm = {"TP": tp, "FP": fp, "TN": tn, "FN": fn}
    metrics = compute_metrics(tp, fp, tn, fn)
    return cm, metrics


def save_nb_plot(
    cm: Dict[str, int],
    metrics: Dict[str, float],
    theory: Dict[str, float],
    out_path: Path,
) -> None:
    """Будує візуалізацію матриці помилок і порівняння метрик класифікатора."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=300)

    # Матриця помилок
    matrix = np.array([[cm["TP"], cm["FN"]], [cm["FP"], cm["TN"]]])
    im = ax1.imshow(matrix, cmap="Blues")
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Прогноз: Spam", "Прогноз: Ham"])
    ax1.set_yticklabels(["Факт: Spam", "Факт: Ham"])
    ax1.set_title("Матриця помилок (N = 10 000)")
    labels = [["TP", "FN"], ["FP", "TN"]]
    thresh = matrix.max() / 2.0
    for i in range(2):
        for j in range(2):
            color = "white" if matrix[i, j] > thresh else "black"
            ax1.text(
                j,
                i,
                f"{labels[i][j]} = {matrix[i, j]}",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    # Порівняння метрик
    names = ["Accuracy", "Precision", "Recall", "F1"]
    exp_vals = [metrics[k] for k in names]
    th_vals = [theory[k] for k in names]
    x = np.arange(len(names))
    w = 0.35
    b1 = ax2.bar(x - w / 2, exp_vals, width=w, color="#1f77b4", label="Експеримент")
    b2 = ax2.bar(x + w / 2, th_vals, width=w, color="#ff7f0e", label="Теорія (MAP)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names)
    ax2.set_ylim(0.70, 1.00)
    ax2.set_ylabel("Значення метрики")
    ax2.set_title("Метрики якості Naive Bayes")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.7)
    ax2.legend()
    for bar in b1:
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.004,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    for bar in b2:
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.004,
            f"{bar.get_height():.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    cm, metrics = simulate_naive_bayes(N_MESSAGES, SEED)
    theory = theoretical_metrics()

    print("=== Блок 3. Наївний байєсівський класифікатор (Spam / Ham) ===")
    print(f"Тестова вибірка N = {N_MESSAGES}, seed = {SEED}")
    print("\nТаблиця рішень MAP для векторів ознак X = (free, click):")
    print(f"{'X=(x1,x2)':<12} {'Score(Spam)':>13} {'Score(Ham)':>13} {'P(Spam|X)':>12} {'Клас MAP':>10}")
    for x1 in (0, 1):
        for x2 in (0, 1):
            s_s, s_h = posterior_scores(x1, x2)
            p_post = s_s / (s_s + s_h)
            cls = predict_class(x1, x2)
            print(f"({x1}, {x2})      {s_s:>13.6f} {s_h:>13.6f} {p_post:>12.6f} {cls:>10}")

    print(
        f"\nМатриця помилок: TP = {cm['TP']}, FP = {cm['FP']}, "
        f"TN = {cm['TN']}, FN = {cm['FN']}"
    )
    print(f"{'Метрика':<12} {'Теоретична':>12} {'Експеримент':>13} {'Похибка':>11}")
    for k in ("Accuracy", "Precision", "Recall", "F1"):
        err = abs(metrics[k] - theory[k])
        print(f"{k:<12} {theory[k]:>12.6f} {metrics[k]:>13.6f} {err:>11.6f}")

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block3_confusion_matrix.png"
    save_nb_plot(cm, metrics, theory, out_path)
    print(f"\nГрафік збережено: {out_path}")


if __name__ == "__main__":
    main()
