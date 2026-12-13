"""
Практична робота № 9-10: Неперервні випадкові величини, закони розподілу
та статистичне моделювання в аналізі продуктивності ПЗ.
Блок 4. Професійні комплексні задачі.
Варіант 6: Черга Kafka/RabbitMQ — X ~ Exp(lambda = 0.5) с.

Теоретичні значення:
    M[X] = 1 / 0.5 = 2.0000 с,  sigma[X] = 2.0000 с
    p50 = -ln(0.50) / 0.5 ≈ 1.3863 с
    p90 = -ln(0.10) / 0.5 ≈ 4.6052 с
    p95 = -ln(0.05) / 0.5 ≈ 5.9915 с
    p99 = -ln(0.01) / 0.5 ≈ 9.2103 с
Симуляція: N = 100 000 повідомлень.

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

SEED = 42
N_MESSAGES = 100_000
LAMBDA = 0.5


def theoretical_exp_stats(lam: float = LAMBDA) -> Dict[str, float]:
    """Точні характеристики показникового розподілу Exp(lambda)."""
    return {
        "M[X] (с)": 1.0 / lam,
        "sigma[X] (с)": 1.0 / lam,
        "p50 (с)": -math.log(1.0 - 0.50) / lam,
        "p90 (с)": -math.log(1.0 - 0.90) / lam,
        "p95 (с)": -math.log(1.0 - 0.95) / lam,
        "p99 (с)": -math.log(1.0 - 0.99) / lam,
    }


def simulate_kafka_queue(
    n_messages: int = N_MESSAGES,
    lam: float = LAMBDA,
    seed: int = SEED,
) -> Tuple[Dict[str, float], float]:
    """Симулює час обробки N повідомлень у черзі Kafka/RabbitMQ."""
    rng = np.random.default_rng(seed)
    samples = rng.exponential(scale=1.0 / lam, size=n_messages)

    p50, p90, p95, p99 = np.percentile(samples, [50, 90, 95, 99])
    p99_theory = -math.log(0.01) / lam
    exceed_p99 = float(np.mean(samples > p99_theory))

    stats = {
        "M[X] (с)": float(np.mean(samples)),
        "sigma[X] (с)": float(np.std(samples, ddof=1)),
        "p50 (с)": float(p50),
        "p90 (с)": float(p90),
        "p95 (с)": float(p95),
        "p99 (с)": float(p99),
    }
    return stats, exceed_p99


def main() -> None:
    theory = theoretical_exp_stats(LAMBDA)
    stats, exceed_p99 = simulate_kafka_queue(N_MESSAGES, LAMBDA, SEED)

    print("=== Блок 4. Варіант 6: Черга Kafka/RabbitMQ — Exp(0.5) с ===")
    print(f"lambda = {LAMBDA}, N = {N_MESSAGES} повідомлень, seed = {SEED}")
    print(f"{'Показник':<14} {'Теоретичний':>13} {'Вибірковий':>13} {'Похибка':>11} {'Відн., %':>10}")
    for key in theory:
        t_val = theory[key]
        s_val = stats[key]
        err = abs(s_val - t_val)
        rel = err / t_val * 100.0
        print(f"{key:<14} {t_val:>13.4f} {s_val:>13.4f} {err:>11.4f} {rel:>9.3f}%")

    print()
    print(
        f"Частка повідомлень із затримкою > теор. p99 ({theory['p99 (с)']:.4f} с): "
        f"{exceed_p99 * 100:.3f}% (теорія: 1.000%)"
    )


if __name__ == "__main__":
    main()
