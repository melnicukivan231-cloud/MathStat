"""
Практична робота № 3-4: Комбінаторні моделі та розрахунок ймовірностей у програмних системах.
Блок 1: Дослідження колізій у просторі випадкових ключів (парадокс днів народження).

Параметри:
    N = 365 (потужність простору ключів)
    k in {5, 10, 15, 20, 23, 30, 40, 50, 60, 70, 80}
    M = 10 000 симуляцій для кожного k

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
SPACE_SIZE = 365
SIMULATIONS = 10_000
K_VALUES = [5, 10, 15, 20, 23, 30, 40, 50, 60, 70, 80]


def theoretical_collision_probability(n: int, k: int) -> float:
    """Точна ймовірність хоча б однієї колізії: P = 1 - A(n, k) / n^k."""
    if k > n:
        return 1.0
    p_no_collision = 1.0
    for i in range(k):
        p_no_collision *= (n - i) / n
    return 1.0 - p_no_collision


def simulate_collisions(
    n: int = SPACE_SIZE,
    k_values: List[int] = K_VALUES,
    m_trials: int = SIMULATIONS,
    seed: int = SEED,
) -> List[Dict[str, float]]:
    """Виконує симуляцію генерації k ключів у просторі розміром n."""
    rng = random.Random(seed)
    results: List[Dict[str, float]] = []

    for k in k_values:
        collision_count = 0
        for _ in range(m_trials):
            keys = [rng.randrange(n) for _ in range(k)]
            if len(keys) != len(set(keys)):
                collision_count += 1

        w = collision_count / m_trials
        p = theoretical_collision_probability(n, k)
        delta = abs(w - p)
        results.append({"k": k, "W": w, "P": p, "Delta": delta})

    return results


def save_collision_plot(results: List[Dict[str, float]], out_path: Path) -> None:
    """Будує графік залежності ймовірності колізії від кількості елементів k."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ks = [r["k"] for r in results]
    ws = [r["W"] for r in results]
    ps = [r["P"] for r in results]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(ks, ps, linestyle="--", linewidth=1.6, color="#d62728", label="Теоретична P(колізія)")
    ax.plot(ks, ws, marker="o", linewidth=1.5, color="#1f77b4", label="Експеримент W(колізія)")
    ax.axhline(0.5, color="#7f7f7f", linestyle=":", linewidth=1.1, label="Поріг 50% (k = 23)")
    ax.axvline(23, color="#7f7f7f", linestyle=":", linewidth=1.1)
    ax.set_title("Ймовірність виникнення колізії у просторі N = 365")
    ax.set_xlabel("Кількість згенерованих ключів k")
    ax.set_ylabel("Ймовірність колізії")
    ax.grid(True, linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    results = simulate_collisions()

    print("=== Блок 1. Дослідження колізій у просторі випадкових ключів ===")
    print(f"N = {SPACE_SIZE}, M = {SIMULATIONS}, seed = {SEED}")
    print(f"{'k':<6} {'W':<12} {'P':<12} {'Delta':<12}")
    for row in results:
        print(f"{int(row['k']):<6} {row['W']:<12.6f} {row['P']:<12.6f} {row['Delta']:<12.6f}")

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block1_collisions.png"
    save_collision_plot(results, out_path)


if __name__ == "__main__":
    main()
