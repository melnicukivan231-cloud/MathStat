"""
Практична робота № 9-10: Неперервні випадкові величини, закони розподілу
та статистичне моделювання в аналізі продуктивності ПЗ.
Блок 3: Перцентильний аналіз затримок ПЗ — Latency Tail Analysis.

Модель суміші розподілів (N = 100 000 запитів):
    90% штатних запитів:  X1 ~ N(20, 4^2) мс
    10% складних / GC:    X2 ~ Exp(0.01) мс (M[X2] = 100 мс)
    Теоретичні моменти суміші: M[X] = 28.0 мс, sigma[X] ≈ 39.88 мс.

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SEED = 42
N_REQUESTS = 100_000
P_NORMAL = 0.90
MU_NORM = 20.0
SIGMA_NORM = 4.0
LAMBDA_EXP = 0.01


def simulate_latency_mixture(
    n_requests: int = N_REQUESTS,
    seed: int = SEED,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Моделює N затримок як суміш 0.90*N(20, 4^2) + 0.10*Exp(0.01)."""
    rng = np.random.default_rng(seed)
    is_normal = rng.random(n_requests) < P_NORMAL

    x_norm = rng.normal(MU_NORM, SIGMA_NORM, size=n_requests)
    x_exp = rng.exponential(1.0 / LAMBDA_EXP, size=n_requests)
    latencies = np.where(is_normal, x_norm, x_exp)

    p50, p90, p95, p99 = np.percentile(latencies, [50, 90, 95, 99])
    stats = {
        "mean": float(np.mean(latencies)),
        "std": float(np.std(latencies, ddof=1)),
        "p50": float(p50),
        "p90": float(p90),
        "p95": float(p95),
        "p99": float(p99),
    }
    return latencies, stats


def save_latency_plot(
    latencies: np.ndarray,
    stats: Dict[str, float],
    out_path: Path,
) -> None:
    """Будує гістограму щільності та ECDF F(x) з вертикальними лініями перцентилів."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=300)
    x_max = max(280.0, stats["p99"] * 1.18)

    pct_styles = [
        ("p50", stats["p50"], "#2ca02c", f"p50 = {stats['p50']:.1f} мс"),
        ("p90", stats["p90"], "#ff7f0e", f"p90 = {stats['p90']:.1f} мс"),
        ("p95", stats["p95"], "#9467bd", f"p95 = {stats['p95']:.1f} мс"),
        ("p99", stats["p99"], "#d62728", f"p99 = {stats['p99']:.1f} мс"),
    ]

    # Гістограма щільності (PDF)
    ax1.hist(
        latencies[latencies <= x_max],
        bins=70,
        range=(0.0, x_max),
        density=True,
        color="#4c8bf5",
        alpha=0.65,
        edgecolor="white",
        linewidth=0.3,
        label="Щільність затримок",
    )
    for _, val, color, label in pct_styles:
        ax1.axvline(val, color=color, linestyle="--", linewidth=1.4, label=label)
    ax1.set_title("Гістограма щільності затримок (PDF)")
    ax1.set_xlabel("Затримка X (мс)")
    ax1.set_ylabel("Щільність f(x)")
    ax1.set_xlim(0.0, x_max)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="upper right", fontsize=8.2)

    # Функція розподілу F(x) (ECDF)
    sorted_lat = np.sort(latencies)
    ecdf_y = np.arange(1, len(sorted_lat) + 1) / len(sorted_lat)
    mask = sorted_lat <= x_max
    s_vis = sorted_lat[mask]
    y_vis = ecdf_y[mask]
    step = max(1, len(s_vis) // 1200)
    ax2.plot(s_vis[::step], y_vis[::step], linewidth=1.8, color="#1f77b4", label="ECDF F(x)")
    for _, val, color, label in pct_styles:
        ax2.axvline(val, color=color, linestyle="--", linewidth=1.4, label=label)
    ax2.set_title("Емпірична функція розподілу F(x)")
    ax2.set_xlabel("Затримка X (мс)")
    ax2.set_ylabel("F(x) = P(X ≤ x)")
    ax2.set_xlim(0.0, x_max)
    ax2.set_ylim(0.0, 1.03)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    latencies, stats = simulate_latency_mixture(N_REQUESTS, SEED)

    # Точні теоретичні моменти суміші
    mean_th = P_NORMAL * MU_NORM + (1.0 - P_NORMAL) * (1.0 / LAMBDA_EXP)
    ex2_th = P_NORMAL * (MU_NORM ** 2 + SIGMA_NORM ** 2) + (1.0 - P_NORMAL) * (
        2.0 / (LAMBDA_EXP ** 2)
    )
    std_th = math.sqrt(ex2_th - mean_th ** 2)

    print("=== Блок 3. Перцентильний аналіз затримок ПЗ (Latency Tail Analysis) ===")
    print(f"Суміш: 90% N(20, 4^2) + 10% Exp(0.01), N = {N_REQUESTS}, seed = {SEED}")
    print(f"Середнє M[X] : вибіркове = {stats['mean']:.4f} мс (теорія = {mean_th:.4f} мс)")
    print(f"СКВ sigma[X] : вибіркове = {stats['std']:.4f} мс (теорія = {std_th:.4f} мс)")
    print(f"Медіана p50  : {stats['p50']:.4f} мс")
    print(f"Перцентиль p90: {stats['p90']:.4f} мс")
    print(f"Перцентиль p95: {stats['p95']:.4f} мс")
    print(f"Перцентиль p99: {stats['p99']:.4f} мс")
    print(f"Відношення p99 / p50 = {stats['p99'] / stats['p50']:.2f}x")

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block3_latency_tail.png"
    save_latency_plot(latencies, stats, out_path)
    print(f"Графік збережено: {out_path}")


if __name__ == "__main__":
    main()
