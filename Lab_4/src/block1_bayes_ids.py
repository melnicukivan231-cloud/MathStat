"""
Практична робота № 7-8: Формула повної ймовірності та формула Байєса
в ймовірнісній класифікації та діагностиці програмних систем.
Блок 1: Моделювання байєсівського оновлення ймовірностей у системі WAF/IDS.

Гіпотези (повна група):
    H1 = Легітимний користувач: P(H1) = 0.90, P(A|H1) = 0.01
    H2 = Пошуковий бот/скрапер: P(H2) = 0.08, P(A|H2) = 0.25
    H3 = Атака (XSS/SQLi):      P(H3) = 0.02, P(A|H3) = 0.90

Теоретичні значення:
    P(A) = 0.047
    P(H1|A) = 0.009/0.047 ≈ 0.191489
    P(H2|A) = 0.020/0.047 ≈ 0.425532
    P(H3|A) = 0.018/0.047 ≈ 0.382979

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
PRIORS = (0.90, 0.08, 0.02)
LIKELIHOODS = (0.01, 0.25, 0.90)
N_VALUES = [100, 1_000, 10_000, 100_000, 1_000_000]


def theoretical_bayes() -> Dict[str, float]:
    """Обчислює точну повну ймовірність P(A) та апостеріорні ймовірності P(Hi|A)."""
    joints = [p * lk for p, lk in zip(PRIORS, LIKELIHOODS)]
    p_a = sum(joints)
    return {
        "P(A)": p_a,
        "P(H1|A)": joints[0] / p_a,
        "P(H2|A)": joints[1] / p_a,
        "P(H3|A)": joints[2] / p_a,
    }


def simulate_ids(
    n_values: List[int] = N_VALUES,
    seed: int = SEED,
) -> List[Dict[str, float]]:
    """Симулює N HTTP-запитів для кожного обсягу вибірки та оцінює апостеріорні частоти."""
    rng = random.Random(seed)
    theory = theoretical_bayes()
    p1, p2, _ = PRIORS
    c1 = p1
    c2 = p1 + p2
    lk1, lk2, lk3 = LIKELIHOODS

    results: List[Dict[str, float]] = []
    for n in n_values:
        m_a = 0
        m_h1_a = 0
        m_h2_a = 0
        m_h3_a = 0

        for _ in range(n):
            r = rng.random()
            if r < c1:
                if rng.random() < lk1:
                    m_a += 1
                    m_h1_a += 1
            elif r < c2:
                if rng.random() < lk2:
                    m_a += 1
                    m_h2_a += 1
            else:
                if rng.random() < lk3:
                    m_a += 1
                    m_h3_a += 1

        w_a = m_a / n
        w_h1 = m_h1_a / m_a if m_a else 0.0
        w_h2 = m_h2_a / m_a if m_a else 0.0
        w_h3 = m_h3_a / m_a if m_a else 0.0
        delta_h3 = abs(w_h3 - theory["P(H3|A)"])

        results.append(
            {
                "N": n,
                "M(A)": m_a,
                "W(A)": w_a,
                "W(H1|A)": w_h1,
                "W(H2|A)": w_h2,
                "W(H3|A)": w_h3,
                "Delta": delta_h3,
            }
        )

    return results


def save_ids_plot(results: List[Dict[str, float]], out_path: Path) -> None:
    """Будує графік збіжності W(H3|A) до теоретичного байєсівського значення 0.3830."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ns = [r["N"] for r in results]
    ws = [r["W(H3|A)"] for r in results]
    p_target = theoretical_bayes()["P(H3|A)"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(ns, ws, marker="o", linewidth=1.8, color="#1f77b4", label="Експеримент W(H3|A)")
    ax.axhline(
        p_target,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Теоретична P(H3|A) ≈ {p_target:.4f}",
    )
    ax.set_xscale("log")
    ax.set_title("Збіжність апостеріорної оцінки W(H3|A) до 0.3830 (WAF/IDS)")
    ax.set_xlabel("Кількість запитів N (лог. шкала)")
    ax.set_ylabel("Апостеріорна ймовірність W(H3|A)")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    theory = theoretical_bayes()
    results = simulate_ids()

    print("=== Блок 1. Байєсівське оновлення ймовірностей (WAF/IDS) ===")
    print(
        f"Теорія: P(A)={theory['P(A)']:.4f}, P(H1|A)={theory['P(H1|A)']:.6f}, "
        f"P(H2|A)={theory['P(H2|A)']:.6f}, P(H3|A)={theory['P(H3|A)']:.6f}"
    )
    print(
        f"{'N':>10} {'M(A)':>8} {'W(A)':>10} {'W(H1|A)':>10} "
        f"{'W(H2|A)':>10} {'W(H3|A)':>10} {'Delta':>10}"
    )
    for r in results:
        print(
            f"{int(r['N']):>10} {int(r['M(A)']):>8} {r['W(A)']:>10.6f} "
            f"{r['W(H1|A)']:>10.6f} {r['W(H2|A)']:>10.6f} "
            f"{r['W(H3|A)']:>10.6f} {r['Delta']:>10.6f}"
        )

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block1_bayes_ids.png"
    save_ids_plot(results, out_path)
    print(f"Графік збережено: {out_path}")


if __name__ == "__main__":
    main()
