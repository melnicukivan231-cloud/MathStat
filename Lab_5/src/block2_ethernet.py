"""
Практична робота № 9-10: Неперервні випадкові величини, закони розподілу
та статистичне моделювання в аналізі продуктивності ПЗ.
Блок 2. Аналіз неперервної випадкової величини за варіантом.
Варіант 6: Розмір Ethernet-пакета X ~ U(64, 1500) байт.

Теоретичні характеристики:
    f(x) = 1 / 1436 ≈ 0.00069638 на [64, 1500]
    M[X] = (64 + 1500) / 2 = 782.00 байт
    D[X] = (1500 - 64)^2 / 12 ≈ 171841.3333 байт^2
    sigma[X] ≈ 414.5375 байт
    P(X > 1000) = 500 / 1436 ≈ 0.348189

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
N_SAMPLES = 100_000
A_MIN = 64.0
B_MAX = 1500.0
THRESHOLD = 1000.0


def theoretical_uniform() -> Dict[str, float]:
    """Точні характеристики рівномірного розподілу U(64, 1500)."""
    span = B_MAX - A_MIN
    mean = (A_MIN + B_MAX) / 2.0
    var = (span ** 2) / 12.0
    std = math.sqrt(var)
    p_gt = (B_MAX - THRESHOLD) / span
    return {
        "M[X] (байт)": mean,
        "D[X] (байт^2)": var,
        "sigma[X] (байт)": std,
        "P(X > 1000)": p_gt,
    }


def simulate_ethernet_packets(
    n_samples: int = N_SAMPLES,
    seed: int = SEED,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Генерує вибірку розмірів Ethernet-пакетів та обчислює вибіркові оцінки."""
    rng = np.random.default_rng(seed)
    samples = rng.uniform(A_MIN, B_MAX, size=n_samples)

    mean = float(np.mean(samples))
    var = float(np.var(samples, ddof=1))
    std = float(np.std(samples, ddof=1))
    p_gt = float(np.mean(samples > THRESHOLD))

    return samples, {
        "M[X] (байт)": mean,
        "D[X] (байт^2)": var,
        "sigma[X] (байт)": std,
        "P(X > 1000)": p_gt,
    }


def save_ethernet_plot(samples: np.ndarray, out_path: Path) -> None:
    """Будує гістограму щільності та ECDF для X ~ U(64, 1500)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.8), dpi=300)

    # PDF
    ax1.hist(
        samples,
        bins=36,
        density=True,
        color="#4c8bf5",
        alpha=0.65,
        edgecolor="white",
        linewidth=0.4,
        label="Гістограма вибірки",
    )
    ax1.hlines(
        1.0 / (B_MAX - A_MIN),
        A_MIN,
        B_MAX,
        colors="#d62728",
        linestyles="--",
        linewidth=1.8,
        label=f"Теорія f(x) = 1/1436",
    )
    ax1.axvline(THRESHOLD, color="#2ca02c", linestyle=":", linewidth=1.6, label="Поріг X = 1000 байт")
    ax1.set_title("Щільність розподілу f(x) для U(64, 1500)")
    ax1.set_xlabel("Розмір пакета X (байт)")
    ax1.set_ylabel("Щільність f(x)")
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower right", fontsize=8.5)

    # ECDF vs CDF
    sorted_s = np.sort(samples)
    ecdf_y = np.arange(1, len(sorted_s) + 1) / len(sorted_s)
    step = max(1, len(sorted_s) // 1000)
    ax2.plot(sorted_s[::step], ecdf_y[::step], linewidth=1.8, color="#1f77b4", label="ECDF (експеримент)")
    x_grid = np.linspace(A_MIN, B_MAX, 200)
    ax2.plot(
        x_grid,
        (x_grid - A_MIN) / (B_MAX - A_MIN),
        linestyle="--",
        linewidth=1.6,
        color="#d62728",
        label="Теорія F(x) = (x−64)/1436",
    )
    ax2.axvline(THRESHOLD, color="#2ca02c", linestyle=":", linewidth=1.4)
    ax2.set_title("Функція розподілу F(x) та ECDF")
    ax2.set_xlabel("Розмір пакета X (байт)")
    ax2.set_ylabel("Ймовірність F(x)")
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> None:
    theory = theoretical_uniform()
    samples, stats = simulate_ethernet_packets(N_SAMPLES, SEED)

    print("=== Блок 2. Варіант 6: Розмір Ethernet-пакета X ~ U(64, 1500) байт ===")
    print(f"N = {N_SAMPLES}, seed = {SEED}")
    print(f"{'Характеристика':<18} {'Теоретична':>14} {'Вибіркова':>14} {'Похибка':>12} {'Відн., %':>10}")
    for key in theory:
        t_val = theory[key]
        s_val = stats[key]
        err = abs(s_val - t_val)
        rel = err / abs(t_val) * 100.0
        print(f"{key:<18} {t_val:>14.4f} {s_val:>14.4f} {err:>12.4f} {rel:>9.3f}%")

    out_path = Path(__file__).resolve().parent.parent / "graphics" / "block2_ethernet.png"
    save_ethernet_plot(samples, out_path)
    print(f"Графік збережено: {out_path}")


if __name__ == "__main__":
    main()
