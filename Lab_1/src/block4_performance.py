"""
Практична робота № 1-2: Моделювання випадкових подій засобами програмування.
Блок 4. Професійні комплексні задачі.
Варіант 6: Продуктивність алгоритму.

Вихідні дані (1000 запусків алгоритму):
    E1 (< 1 с):    700 запусків
    E2 (1–3 с):    250 запусків
    E3 (> 3 с):     50 запусків

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from typing import Dict, Tuple

SEED = 42
SIMULATION_RUNS = 100_000

OBSERVED_COUNTS: Dict[str, int] = {
    "< 1 с": 700,
    "1–3 с": 250,
    "> 3 с": 50,
}


def compute_empirical_probabilities(
    counts: Dict[str, int] = OBSERVED_COUNTS,
) -> Tuple[int, Dict[str, float]]:
    """Обчислює статистичні ймовірності діапазонів часу виконання за даними спостережень."""
    total = sum(counts.values())
    probs = {label: count / total for label, count in counts.items()}
    return total, probs


def simulate_performance(
    probs: Dict[str, float],
    n_runs: int = SIMULATION_RUNS,
    seed: int = SEED,
) -> Dict[str, float]:
    """Виконує Монте-Карло симуляцію запусків алгоритму із заданим розподілом."""
    rng = random.Random(seed)
    p_fast = probs["< 1 с"]
    p_medium_cum = p_fast + probs["1–3 с"]

    sim_counts = {"< 1 с": 0, "1–3 с": 0, "> 3 с": 0}
    for _ in range(n_runs):
        r = rng.random()
        if r < p_fast:
            sim_counts["< 1 с"] += 1
        elif r < p_medium_cum:
            sim_counts["1–3 с"] += 1
        else:
            sim_counts["> 3 с"] += 1

    return {label: count / n_runs for label, count in sim_counts.items()}


def main() -> None:
    total, probs = compute_empirical_probabilities()
    sim_probs = simulate_performance(probs, SIMULATION_RUNS, SEED)

    most_likely_event = max(probs.items(), key=lambda item: item[1])
    total_prob = sum(probs.values())
    sla_prob = probs["< 1 с"] + probs["1–3 с"]

    print("=== Блок 4. Варіант 6: Продуктивність алгоритму ===")
    print(f"Спостереження: {total} запусків; Монте-Карло симуляція: N = {SIMULATION_RUNS}, seed = {SEED}")
    print(f"{'Діапазон':<12} {'Кількість':>10} {'Ймовірність P':>15} {'Симуляція W':>14} {'Похибка':>12}")
    for label, count in OBSERVED_COUNTS.items():
        p_val = probs[label]
        w_val = sim_probs[label]
        err = abs(w_val - p_val)
        print(f"{label:<12} {count:>10} {p_val:>15.6f} {w_val:>14.6f} {err:>12.6f}")

    print()
    print(f"Перевірка повноти групи: ΣP = {total_prob:.6f}")
    print(
        f"Найімовірніша подія: '{most_likely_event[0]}' "
        f"(P = {most_likely_event[1]:.2f}, або {most_likely_event[1] * 100:.1f}%)"
    )
    print(f"Частка запусків у межах ≤ 3 с (P(< 1 с) + P(1–3 с)) = {sla_prob:.2f} ({sla_prob * 100:.1f}%)")


if __name__ == "__main__":
    main()
