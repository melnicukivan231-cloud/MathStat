"""
Практична робота № 1-2: Моделювання випадкових подій засобами програмування.
Блок 1: Прості події (випробування Бернуллі) та перевірка Закону великих чисел (ЗВЧ).
Блок 3: Геометрична ймовірність методом Монте-Карло (оцінка числа π).

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SEED = 42
BERNOULLI_P = 0.3
BLOCK1_N_VALUES = [10, 100, 1_000, 10_000, 100_000, 1_000_000]
BLOCK3_N_VALUES = [100, 1_000, 10_000, 100_000, 1_000_000]


def simulate_bernoulli_lln(
    p_theoretical: float = BERNOULLI_P,
    n_values: List[int] = BLOCK1_N_VALUES,
    seed: int = SEED,
) -> List[Dict[str, float]]:
    """Виконує симуляцію випробувань Бернуллі для заданого набору N."""
    rng = random.Random(seed)
    results: List[Dict[str, float]] = []

    for n in n_values:
        successes = sum(1 for _ in range(n) if rng.random() < p_theoretical)
        freq = successes / n
        abs_error = abs(freq - p_theoretical)
        results.append(
            {
                "N": n,
                "M": successes,
                "W": freq,
                "P": p_theoretical,
                "Delta": abs_error,
            }
        )

    return results


def simulate_monte_carlo_pi(
    n_values: List[int] = BLOCK3_N_VALUES,
    seed: int = SEED + 100,
) -> List[Dict[str, float]]:
    """Оцінює число π методом Монте-Карло у квадраті [-1, 1] x [-1, 1]."""
    rng = random.Random(seed)
    results: List[Dict[str, float]] = []

    for n in n_values:
        inside = 0
        for _ in range(n):
            x = rng.uniform(-1.0, 1.0)
            y = rng.uniform(-1.0, 1.0)
            if x * x + y * y <= 1.0:
                inside += 1
        pi_est = 4.0 * inside / n
        abs_error = abs(pi_est - math.pi)
        results.append(
            {
                "N": n,
                "M": inside,
                "pi_est": pi_est,
                "pi_true": math.pi,
                "Delta": abs_error,
            }
        )

    return results


def print_block1_table(results: List[Dict[str, float]]) -> None:
    """Виводить таблицю результатів Блоку 1 у консоль."""
    print("=== Блок 1. Перевірка Закону великих чисел (випробування Бернуллі) ===")
    print(f"Теоретична ймовірність P(A) = {BERNOULLI_P:.6f}, seed = {SEED}")
    print(f"{'N':>10} {'M':>10} {'W(A)':>12} {'P(A)':>12} {'Delta':>12}")
    for row in results:
        print(
            f"{int(row['N']):>10} {int(row['M']):>10} "
            f"{row['W']:>12.6f} {row['P']:>12.6f} {row['Delta']:>12.6f}"
        )
    print()


def print_block3_table(results: List[Dict[str, float]]) -> None:
    """Виводить таблицю результатів Блоку 3 у консоль."""
    print("=== Блок 3. Оцінка числа π методом Монте-Карло ===")
    print(f"Точне значення math.pi = {math.pi:.6f}, seed = {SEED + 100}")
    print(f"{'N':>10} {'M':>10} {'pi_est':>12} {'math.pi':>12} {'Delta':>12}")
    for row in results:
        print(
            f"{int(row['N']):>10} {int(row['M']):>10} "
            f"{row['pi_est']:>12.6f} {row['pi_true']:>12.6f} {row['Delta']:>12.6f}"
        )
    print()


def save_plots(
    block1_results: List[Dict[str, float]],
    block3_results: List[Dict[str, float]],
    graphics_dir: Path,
) -> None:
    """Будує та зберігає графіки збіжності для Блоку 1 та Блоку 3."""
    graphics_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
        }
    )

    n1 = [row["N"] for row in block1_results]
    w1 = [row["W"] for row in block1_results]

    n3 = [row["N"] for row in block3_results]
    pi3 = [row["pi_est"] for row in block3_results]

    # 1. Зведений графік (graphics/simulation_results.png)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=300)

    ax1.plot(n1, w1, marker="o", linewidth=1.8, color="#1f77b4", label="Статистична частота W(A)")
    ax1.axhline(
        BERNOULLI_P,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Теоретична P(A) = {BERNOULLI_P}",
    )
    ax1.set_xscale("log")
    ax1.set_title("Блок 1: Збіжність частоти за ЗВЧ")
    ax1.set_xlabel("Кількість випробувань N (лог. шкала)")
    ax1.set_ylabel("Відносна частота W(A)")
    ax1.grid(True, which="both", linestyle=":", alpha=0.7)
    ax1.legend()

    ax2.plot(n3, pi3, marker="s", linewidth=1.8, color="#2ca02c", label="Оцінка Монте-Карло 4·M/N")
    ax2.axhline(
        math.pi,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Точне значення π ≈ {math.pi:.6f}",
    )
    ax2.set_xscale("log")
    ax2.set_title("Блок 3: Збіжність оцінки числа π")
    ax2.set_xlabel("Кількість точок N (лог. шкала)")
    ax2.set_ylabel("Оцінка числа π")
    ax2.grid(True, which="both", linestyle=":", alpha=0.7)
    ax2.legend()

    fig.tight_layout()
    fig.savefig(graphics_dir / "simulation_results.png", dpi=300)
    plt.close(fig)

    # 2. Окремий графік для Блоку 1 (для звіту)
    fig1, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(n1, w1, marker="o", linewidth=1.8, color="#1f77b4", label="Експеримент W(A)")
    ax.axhline(
        BERNOULLI_P,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Теоретичне значення P(A) = {BERNOULLI_P}",
    )
    ax.set_xscale("log")
    ax.set_title("Збіжність відносної частоти W(A) до P(A) при зростанні N")
    ax.set_xlabel("Кількість випробувань N")
    ax.set_ylabel("Відносна частота W(A)")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig1.tight_layout()
    fig1.savefig(graphics_dir / "block1_lln.png", dpi=300)
    plt.close(fig1)

    # 3. Окремий графік для Блоку 3 (для звіту)
    fig3, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(n3, pi3, marker="o", linewidth=1.8, color="#1f77b4", label="Експеримент (4·M/N)")
    ax.axhline(
        math.pi,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Теоретичне значення π = {math.pi:.6f}",
    )
    ax.set_xscale("log")
    ax.set_title("Збіжність оцінки числа π методом Монте-Карло")
    ax.set_xlabel("Кількість точок N")
    ax.set_ylabel("Оцінка числа π")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig3.tight_layout()
    fig3.savefig(graphics_dir / "block3_pi.png", dpi=300)
    plt.close(fig3)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    graphics_dir = project_root / "graphics"

    block1_results = simulate_bernoulli_lln()
    print_block1_table(block1_results)

    block3_results = simulate_monte_carlo_pi()
    print_block3_table(block3_results)

    save_plots(block1_results, block3_results, graphics_dir)
    print(f"Графіки збережено в: {graphics_dir}")


if __name__ == "__main__":
    main()
