"""
Практична робота № 5-6: Умовна ймовірність, теореми додавання та множення ймовірностей
у діагностиці та аналізі програмних систем.
Блок 2. Класична та умовна ймовірність за варіантом.
Варіант 6: Спрацювання правил Web Application Firewall — WAF (сумісні незалежні події).

Умова:
    P(R1) = 0.70, P(R2) = 0.80, правила працюють незалежно.
    N = 100 000 атакуючих запитів.
    Теоретичні значення:
        P(R1 ∩ R2) = 0.56, P(R1 ∪ R2) = 0.94, P(пропуск) = 0.06,
        P(R1|R2) = 0.70, P(R2|R1) = 0.80, P(R1|R1∪R2) = 0.70 / 0.94 ≈ 0.744681.

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from typing import Dict

SEED = 42
N_TRIALS = 100_000
P_R1 = 0.70
P_R2 = 0.80


def theoretical_waf_probabilities() -> Dict[str, float]:
    """Точні теоретичні ймовірності для двох незалежних правил WAF."""
    p_and = P_R1 * P_R2
    p_or = P_R1 + P_R2 - p_and
    p_miss = 1.0 - p_or
    return {
        "R1": P_R1,
        "R2": P_R2,
        "R1 and R2": p_and,
        "R1 or R2": p_or,
        "Пропуск атаки": p_miss,
        "R1 | R2": P_R1,
        "R2 | R1": P_R2,
        "R1 | (R1 or R2)": P_R1 / p_or,
    }


def simulate_waf(
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> Dict[str, float]:
    """Моделює N атакуючих запитів через два незалежні правила WAF."""
    rng = random.Random(seed)
    c_r1 = 0
    c_r2 = 0
    c_and = 0
    c_or = 0
    c_miss = 0

    for _ in range(n_trials):
        r1 = rng.random() < P_R1
        r2 = rng.random() < P_R2
        if r1:
            c_r1 += 1
        if r2:
            c_r2 += 1
        if r1 and r2:
            c_and += 1
        if r1 or r2:
            c_or += 1
        else:
            c_miss += 1

    return {
        "R1": c_r1 / n_trials,
        "R2": c_r2 / n_trials,
        "R1 and R2": c_and / n_trials,
        "R1 or R2": c_or / n_trials,
        "Пропуск атаки": c_miss / n_trials,
        "R1 | R2": c_and / c_r2,
        "R2 | R1": c_and / c_r1,
        "R1 | (R1 or R2)": c_r1 / c_or,
    }


def main() -> None:
    theory = theoretical_waf_probabilities()
    stats = simulate_waf(N_TRIALS, SEED)

    print("=== Блок 2. Варіант 6: Спрацювання правил WAF (сумісні незалежні події) ===")
    print(f"P(R1) = {P_R1:.2f}, P(R2) = {P_R2:.2f}, N = {N_TRIALS}, seed = {SEED}")
    print(f"{'Подія':<18} {'Теоретична':>14} {'Статистична':>14} {'Похибка':>12}")
    for key in theory:
        p_t = theory[key]
        w_s = stats[key]
        err = abs(w_s - p_t)
        print(f"{key:<18} {p_t:>14.6f} {w_s:>14.6f} {err:>12.6f}")

    w_prod = stats["R1"] * stats["R2"]
    w_add = stats["R1"] + stats["R2"] - stats["R1 and R2"]
    print()
    print(
        f"Перевірка множення (незалежність): W(R1)*W(R2) = {w_prod:.6f}, "
        f"W(R1 and R2) = {stats['R1 and R2']:.6f} (|різниця| = {abs(w_prod - stats['R1 and R2']):.6f})"
    )
    print(
        f"Перевірка додавання: W(R1)+W(R2)-W(R1 and R2) = {w_add:.6f} "
        f"(W(R1 or R2) = {stats['R1 or R2']:.6f})"
    )


if __name__ == "__main__":
    main()
