"""
Практична робота № 5-6: Умовна ймовірність, теореми додавання та множення ймовірностей
у діагностиці та аналізі програмних систем.
Блок 3: Надійність серійно-паралельної розподіленої веб-системи методом Монте-Карло.

Структура системи:
    LB (p1 = 0.98) — послідовно
    Web1 (p2 = 0.90) || Web2 (p3 = 0.90) — паралельне резервування
    DB1  (p4 = 0.95) || DB2  (p5 = 0.95) — паралельне резервування

Теоретична надійність:
    P_sys = 0.98 * [1 - (1 - 0.90)^2] * [1 - (1 - 0.95)^2] = 0.9677745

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
P_LB = 0.98
P_WEB1 = 0.90
P_WEB2 = 0.90
P_DB1 = 0.95
P_DB2 = 0.95
N_VALUES = [100, 1_000, 10_000, 100_000, 1_000_000]


def theoretical_reliability() -> float:
    """Обчислює точну надійність серійно-паралельної схеми."""
    p_web = 1.0 - (1.0 - P_WEB1) * (1.0 - P_WEB2)
    p_db = 1.0 - (1.0 - P_DB1) * (1.0 - P_DB2)
    return P_LB * p_web * p_db


def simulate_system_reliability(
    n_values: List[int] = N_VALUES,
    seed: int = SEED,
) -> List[Dict[str, float]]:
    """Моделює N циклів функціонування 5-компонентної серійно-паралельної системи."""
    rng = random.Random(seed)
    p_sys = theoretical_reliability()
    results: List[Dict[str, float]] = []

    for n in n_values:
        ok_count = 0
        for _ in range(n):
            lb_ok = rng.random() < P_LB
            web_ok = (rng.random() < P_WEB1) or (rng.random() < P_WEB2)
            db_ok = (rng.random() < P_DB1) or (rng.random() < P_DB2)
            if lb_ok and web_ok and db_ok:
                ok_count += 1

        w_sys = ok_count / n
        delta = abs(w_sys - p_sys)
        results.append(
            {
                "N": n,
                "M": ok_count,
                "W_sys": w_sys,
                "P_sys": p_sys,
                "Delta": delta,
            }
        )

    return results


def save_reliability_plot(results: List[Dict[str, float]], out_path: Path) -> None:
    """Будує графік збіжності W_sys до теоретичної надійності P_sys."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ns = [r["N"] for r in results]
    ws = [r["W_sys"] for r in results]
    p_sys = results[0]["P_sys"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=300)
    ax.plot(ns, ws, marker="o", linewidth=1.8, color="#1f77b4", label="Експеримент W_sys")
    ax.axhline(
        p_sys,
        color="#d62728",
        linestyle="--",
        linewidth=1.5,
        label=f"Теоретична P_sys ≈ {p_sys:.6f}",
    )
    ax.set_xscale("log")
    ax.set_title("Збіжність оцінки надійності серійно-паралельної системи")
    ax.set_xlabel("Кількість випробувань N (лог. шкала)")
    ax.set_ylabel("Надійність системи W_sys")
    ax.grid(True, which="both", linestyle=":", alpha=0.7)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    p_sys = theoretical_reliability()
    results = simulate_system_reliability()

    print("=== Блок 3. Надійність серійно-паралельної веб-системи ===")
    print(f"Точна надійність P_sys = {p_sys:.7f} (≈ {p_sys:.6f}), seed = {SEED}")
    print(f"{'N':>10} {'M':>10} {'W_sys':>12} {'P_sys':>12} {'Delta':>12}")
    for r in results:
        print(
            f"{int(r['N']):>10} {int(r['M']):>10} "
            f"{r['W_sys']:>12.6f} {r['P_sys']:>12.6f} {r['Delta']:>12.6f}"
        )

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block3_reliability.png"
    save_reliability_plot(results, out_path)
    print(f"Графік збережено: {out_path}")


if __name__ == "__main__":
    main()
