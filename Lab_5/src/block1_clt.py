"""
Практична робота № 9-10: Неперервні випадкові величини, закони розподілу
та статистичне моделювання в аналізі продуктивності ПЗ.
Блок 1: Програмна перевірка Центральної граничної теореми (ЦГТ).

Модель:
    X_i ~ U(0, 1), mu = 0.5, sigma^2 = 1/12
    S_k = sum_{i=1}^k X_i, Z_k = (S_k - 0.5*k) / sqrt(k / 12)
    N = 100 000 значень для k in {1, 2, 5, 12, 30}.

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SEED = 42
N_SAMPLES = 100_000
K_VALUES = [1, 2, 5, 12, 30]


def standard_normal_pdf(z: np.ndarray) -> np.ndarray:
    """Теоретична щільність стандартного нормального розподілу N(0, 1)."""
    return (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * z * z)


def simulate_clt(
    k_values: List[int] = K_VALUES,
    n_samples: int = N_SAMPLES,
    seed: int = SEED,
) -> Tuple[List[Dict[str, float]], Dict[int, np.ndarray]]:
    """Генерує стандартизовані суми Z_k та обчислює вибіркові моменти."""
    rng = np.random.default_rng(seed)
    stats_list: List[Dict[str, float]] = []
    samples_map: Dict[int, np.ndarray] = {}

    for k in k_values:
        s_k = rng.random((n_samples, k)).sum(axis=1)
        z_k = (s_k - 0.5 * k) / math.sqrt(k / 12.0)
        samples_map[k] = z_k

        mean = float(np.mean(z_k))
        var = float(np.var(z_k, ddof=1))
        std = math.sqrt(var)
        centered = (z_k - mean) / std
        skewness = float(np.mean(centered ** 3))
        excess_kurtosis = float(np.mean(centered ** 4) - 3.0)
        theory_kurtosis = -1.2 / k

        stats_list.append(
            {
                "k": k,
                "Mean": mean,
                "Var": var,
                "Skewness": skewness,
                "Kurtosis": excess_kurtosis,
                "TheoryKurt": theory_kurtosis,
            }
        )

    return stats_list, samples_map


def save_clt_plot(samples_map: Dict[int, np.ndarray], out_path: Path) -> None:
    """Будує нормовані гістограми Z_k з накладеною кривою N(0, 1)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    fig, axes = plt.subplots(1, 5, figsize=(13.5, 3.0), dpi=300, sharey=True)
    z_grid = np.linspace(-3.8, 3.8, 300)
    pdf_vals = standard_normal_pdf(z_grid)

    for ax, k in zip(axes, K_VALUES):
        z_k = samples_map[k]
        ax.hist(
            z_k,
            bins=45,
            range=(-3.8, 3.8),
            density=True,
            color="#4c8bf5",
            alpha=0.65,
            edgecolor="white",
            linewidth=0.3,
            label="Експеримент",
        )
        ax.plot(z_grid, pdf_vals, color="#d62728", linewidth=1.6, label="φ(z) N(0,1)")
        ax.set_title(f"k = {k}")
        ax.set_xlabel("z")
        ax.set_xlim(-3.8, 3.8)
        ax.grid(True, linestyle=":", alpha=0.6)

    axes[0].set_ylabel("Щільність f(z)")
    axes[-1].legend(loc="upper right", fontsize=8)
    fig.suptitle("Перевірка ЦГТ: збіжність Z_k до стандартного нормального розподілу N(0, 1)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    stats_list, samples_map = simulate_clt()

    print("=== Блок 1. Перевірка Центральної граничної теореми (X_i ~ U(0, 1)) ===")
    print(f"N = {N_SAMPLES}, seed = {SEED}")
    print(f"{'k':>4} {'M[Zk]':>11} {'D[Zk]':>11} {'Skewness':>11} {'Kurtosis':>11} {'Теор.Kurt':>11}")
    for r in stats_list:
        print(
            f"{int(r['k']):>4} {r['Mean']:>11.6f} {r['Var']:>11.6f} "
            f"{r['Skewness']:>11.6f} {r['Kurtosis']:>11.6f} {r['TheoryKurt']:>11.6f}"
        )

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block1_clt.png"
    save_clt_plot(samples_map, out_path)
    print(f"Графік збережено: {out_path}")


if __name__ == "__main__":
    main()
