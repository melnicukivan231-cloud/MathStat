"""
Практична робота № 5-6: Умовна ймовірність, теореми додавання та множення ймовірностей
у діагностиці та аналізі програмних систем.
Блок 4. Професійні задачі інженерії програмного забезпечення.
Варіант 6: Завантаження ресурсів через CDN дзеркала.

Умова:
    3 незалежні дзеркала CDN з ймовірностями доступності p1 = 0.70, p2 = 0.80, p3 = 0.90.
    Файл завантажується успішно, якщо доступне хоча б одне дзеркало.
    Теоретична ймовірність:
        P(успіх) = 1 - (1 - 0.70)(1 - 0.80)(1 - 0.90) = 1 - 0.006 = 0.994.
    Симуляція: N = 100 000 спроб завантаження.

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from typing import Dict, Tuple

SEED = 42
N_TRIALS = 100_000
MIRROR_PROBS: Tuple[float, float, float] = (0.70, 0.80, 0.90)


def theoretical_cdn_probabilities() -> Dict[str, float]:
    """Точні ймовірності успішного завантаження та повної відмови CDN."""
    p1, p2, p3 = MIRROR_PROBS
    p_fail = (1.0 - p1) * (1.0 - p2) * (1.0 - p3)
    p_success = 1.0 - p_fail
    p_all_up = p1 * p2 * p3
    return {
        "Успішне завантаження": p_success,
        "Повна відмова (0 дзеркал)": p_fail,
        "Усі 3 дзеркала доступні": p_all_up,
    }


def simulate_cdn_downloads(
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> Tuple[int, Dict[str, float]]:
    """Моделює N спроб завантаження файлу через 3 незалежні дзеркала CDN."""
    rng = random.Random(seed)
    p1, p2, p3 = MIRROR_PROBS
    c_success = 0
    c_fail = 0
    c_all_up = 0

    for _ in range(n_trials):
        m1 = rng.random() < p1
        m2 = rng.random() < p2
        m3 = rng.random() < p3
        if m1 or m2 or m3:
            c_success += 1
        else:
            c_fail += 1
        if m1 and m2 and m3:
            c_all_up += 1

    return c_success, {
        "Успішне завантаження": c_success / n_trials,
        "Повна відмова (0 дзеркал)": c_fail / n_trials,
        "Усі 3 дзеркала доступні": c_all_up / n_trials,
    }


def main() -> None:
    theory = theoretical_cdn_probabilities()
    success_count, stats = simulate_cdn_downloads(N_TRIALS, SEED)

    print("=== Блок 4. Варіант 6: Завантаження ресурсів через CDN дзеркала ===")
    print(f"p1 = {MIRROR_PROBS[0]:.2f}, p2 = {MIRROR_PROBS[1]:.2f}, p3 = {MIRROR_PROBS[2]:.2f}, N = {N_TRIALS}, seed = {SEED}")
    print(f"{'Подія':<28} {'Теоретична':>12} {'Статистична':>13} {'Похибка':>11}")
    for event in theory:
        p_t = theory[event]
        w_s = stats[event]
        err = abs(w_s - p_t)
        print(f"{event:<28} {p_t:>12.6f} {w_s:>13.6f} {err:>11.6f}")

    rel_err = abs(stats["Успішне завантаження"] - theory["Успішне завантаження"]) / theory["Успішне завантаження"] * 100
    print()
    print(f"Успішних завантажень: {success_count} із {N_TRIALS}")
    print(f"Відносна похибка оцінки P(успішне завантаження): {rel_err:.4f}%")


if __name__ == "__main__":
    main()
