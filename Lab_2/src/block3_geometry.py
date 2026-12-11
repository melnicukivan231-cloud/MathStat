"""
Практична робота № 3-4: Комбінаторні моделі та розрахунок ймовірностей у програмних системах.
Блок 3: Геометрична ймовірність складної області D методом Монте-Карло.

Область D = {(x, y) in [0, 1]^2 : y <= x^2 та y >= 1 - x}.
Точка перетину: x0 = (sqrt(5) - 1) / 2 ≈ 0.618034.
Точна площа: S(D) = integral_{x0}^{1} (x^2 + x - 1) dx ≈ 0.181695.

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
N_VALUES = [100, 1_000, 10_000, 100_000, 1_000_000]


def exact_area_d() -> float:
    """Обчислює точну площу області D через визначений інтеграл."""
    x0 = (math.sqrt(5.0) - 1.0) / 2.0

    def antiderivative(x: float) -> float:
        return (x ** 3) / 3.0 + (x ** 2) / 2.0 - x

    return antiderivative(1.0) - antiderivative(x0)


def simulate_region_d(
    n_values: List[int] = N_VALUES,
    seed: int = SEED,
) -> List[Dict[str, float]]:
    """Оцінює площу області D методом Монте-Карло для заданих N."""
    rng = random.Random(seed)
    s_exact = exact_area_d()
    results: List[Dict[str, float]] = []

    for n in n_values:
        inside = 0
        for _ in range(n):
            x = rng.random()
            y = rng.random()
            if y <= x * x and y >= 1.0 - x:
                inside += 1
        w = inside / n
        delta = abs(w - s_exact)
        results.append(
            {
                "N": n,
                "M": inside,
                "W": w,
                "S": s_exact,
                "Delta": delta,
            }
        )

    return results


def save_geometry_plot(results: List[Dict[str, float]], out_path: Path) -> None:
    """Будує графік збіжності експериментальної оцінки W(D) до S(D)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ns = [r["N"] for r in results]
    ws = [r["W"] for r in results]
    s_exact = results[0]["S"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(ns, ws, marker="o", linewidth=1.8, color="#1f77b4", label="Експеримент W(D)")
    ax.axhline(
        s_exact,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Теоретичне значення S(D) ≈ {s_exact:.6f}",
    )
    ax.set_xscale("log")
    ax.set_title("Збіжність геометричної ймовірності області D")
    ax.set_xlabel("Кількість точок N")
    ax.set_ylabel("Ймовірність W(D)")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    s_exact = exact_area_d()
    results = simulate_region_d()

    print("=== Блок 3. Геометрична ймовірність області D (Монте-Карло) ===")
    print(f"Точна площа S(D) = {s_exact:.6f}, seed = {SEED}")
    print(f"{'N':>10} {'M':>10} {'W(D)':>12} {'S(D)':>12} {'Delta':>12}")
    for row in results:
        print(
            f"{int(row['N']):>10} {int(row['M']):>10} "
            f"{row['W']:>12.6f} {row['S']:>12.6f} {row['Delta']:>12.6f}"
        )

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block3_geometry.png"
    save_geometry_plot(results, out_path)
    print(f"Графік збережено: {out_path}")


if __name__ == "__main__":
    main()
