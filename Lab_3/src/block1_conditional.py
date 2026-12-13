"""
Практична робота № 5-6: Умовна ймовірність, теореми додавання та множення ймовірностей
у діагностиці та аналізі програмних систем.
Блок 1: Симуляція умовної ймовірності та перевірка незалежності (запити до БД).

Параметри:
    B = «складний JOIN-запит», P(B) = 0.30
    A = «час > 200 мс», P(A|B) = 0.70, P(A|not B) = 0.10
    Теоретичні значення:
        P(A ∩ B) = 0.21, P(A) = 0.28, P(B|A) = 0.75
        P(A) * P(B) = 0.084 != 0.21 => події A і B залежні.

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
P_B = 0.30
P_A_GIVEN_B = 0.70
P_A_GIVEN_NOT_B = 0.10
N_VALUES = [100, 1_000, 10_000, 100_000, 1_000_000]


def theoretical_values() -> Dict[str, float]:
    """Точні теоретичні ймовірності для моделі запитів до БД."""
    p_ab = P_B * P_A_GIVEN_B
    p_a_not_b = (1.0 - P_B) * P_A_GIVEN_NOT_B
    p_a = p_ab + p_a_not_b
    p_b_given_a = p_ab / p_a
    return {
        "P(A)": p_a,
        "P(B)": P_B,
        "P(A&B)": p_ab,
        "P(A|B)": P_A_GIVEN_B,
        "P(B|A)": p_b_given_a,
        "P(A)*P(B)": p_a * P_B,
    }


def simulate_db_queries(
    n_values: List[int] = N_VALUES,
    seed: int = SEED,
) -> List[Dict[str, float]]:
    """Симулює обробку N запитів до БД для кожного обсягу вибірки."""
    rng = random.Random(seed)
    theory = theoretical_values()
    results: List[Dict[str, float]] = []

    for n in n_values:
        m_a = 0
        m_b = 0
        m_ab = 0

        for _ in range(n):
            is_b = rng.random() < P_B
            p_a_cond = P_A_GIVEN_B if is_b else P_A_GIVEN_NOT_B
            is_a = rng.random() < p_a_cond

            if is_a:
                m_a += 1
            if is_b:
                m_b += 1
            if is_a and is_b:
                m_ab += 1

        w_a = m_a / n
        w_b = m_b / n
        w_ab = m_ab / n
        w_a_given_b = m_ab / m_b if m_b else 0.0
        w_b_given_a = m_ab / m_a if m_a else 0.0
        delta_b_given_a = abs(w_b_given_a - theory["P(B|A)"])

        results.append(
            {
                "N": n,
                "W(A)": w_a,
                "W(B)": w_b,
                "W(A&B)": w_ab,
                "W(A|B)": w_a_given_b,
                "W(B|A)": w_b_given_a,
                "Delta": delta_b_given_a,
            }
        )

    return results


def save_conditional_plot(results: List[Dict[str, float]], out_path: Path) -> None:
    """Будує графік збіжності W(B|A) до теоретичного значення P(B|A) = 0.75."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ns = [r["N"] for r in results]
    ws = [r["W(B|A)"] for r in results]
    p_target = theoretical_values()["P(B|A)"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(ns, ws, marker="o", linewidth=1.8, color="#1f77b4", label="Експеримент W(B|A)")
    ax.axhline(
        p_target,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Теоретичне значення P(B|A) = {p_target:.2f}",
    )
    ax.set_xscale("log")
    ax.set_title("Збіжність умовної ймовірності W(B|A) до 0.75")
    ax.set_xlabel("Кількість запитів N (лог. шкала)")
    ax.set_ylabel("Умовна ймовірність W(B|A)")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    theory = theoretical_values()
    results = simulate_db_queries()

    print("=== Блок 1. Умовна ймовірність та перевірка незалежності (запити до БД) ===")
    print(
        f"Теорія: P(A)={theory['P(A)']:.4f}, P(B)={theory['P(B)']:.4f}, "
        f"P(A∩B)={theory['P(A&B)']:.4f}, P(A|B)={theory['P(A|B)']:.4f}, "
        f"P(B|A)={theory['P(B|A)']:.4f}"
    )
    print(
        f"{'N':>10} {'W(A)':>10} {'W(B)':>10} {'W(A∩B)':>10} "
        f"{'W(A|B)':>10} {'W(B|A)':>10} {'Delta':>10}"
    )
    for r in results:
        print(
            f"{int(r['N']):>10} {r['W(A)']:>10.6f} {r['W(B)']:>10.6f} "
            f"{r['W(A&B)']:>10.6f} {r['W(A|B)']:>10.6f} "
            f"{r['W(B|A)']:>10.6f} {r['Delta']:>10.6f}"
        )

    last = results[-1]
    prod = last["W(A)"] * last["W(B)"]
    print()
    print(
        f"Перевірка незалежності (N=10^6): W(A∩B) = {last['W(A&B)']:.6f} "
        f"!= W(A)·W(B) = {prod:.6f} (теорія: 0.210000 != 0.084000) => події ЗАЛЕЖНІ."
    )

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block1_conditional.png"
    save_conditional_plot(results, out_path)
    print(f"Графік збережено: {out_path}")


if __name__ == "__main__":
    main()
