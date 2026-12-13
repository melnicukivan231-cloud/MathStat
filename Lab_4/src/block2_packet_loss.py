"""
Практична робота № 7-8: Формула повної ймовірності та формула Байєса
в ймовірнісній класифікації та діагностиці програмних систем.
Блок 2. Розрахунок гіпотез за варіантом.
Варіант 6: Аналіз причин втрати мережевих пакетів.

Канали передавання трафіку:
    H1 = Оптоволокно: P(H1) = 0.70, P(L|H1) = 0.001
    H2 = Wi-Fi:       P(H2) = 0.20, P(L|H2) = 0.02
    H3 = Mobile 5G:   P(H3) = 0.10, P(L|H3) = 0.05

Теоретичні значення:
    P(L) = 0.0097
    P(H1|L) = 0.0007 / 0.0097 ≈ 0.072165
    P(H2|L) = 0.0040 / 0.0097 ≈ 0.412371
    P(H3|L) = 0.0050 / 0.0097 ≈ 0.515464

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from typing import Dict, Tuple

SEED = 42
N_PACKETS = 100_000
PRIORS = (0.70, 0.20, 0.10)
LOSS_PROBS = (0.001, 0.02, 0.05)


def theoretical_packet_loss() -> Dict[str, float]:
    """Обчислює точну ймовірність втрати P(L) та апостеріорні ймовірності P(Hi|L)."""
    joints = [p * lp for p, lp in zip(PRIORS, LOSS_PROBS)]
    p_l = sum(joints)
    return {
        "P(L) [втрата пакета]": p_l,
        "P(H1|L) [Оптоволокно]": joints[0] / p_l,
        "P(H2|L) [Wi-Fi]": joints[1] / p_l,
        "P(H3|L) [Mobile 5G]": joints[2] / p_l,
    }


def simulate_packet_loss(
    n_packets: int = N_PACKETS,
    seed: int = SEED,
) -> Tuple[int, Dict[str, float]]:
    """Моделює передачу N мережевих пакетів через три типи каналів."""
    rng = random.Random(seed)
    c1 = PRIORS[0]
    c2 = PRIORS[0] + PRIORS[1]
    l1, l2, l3 = LOSS_PROBS

    lost_total = 0
    lost_h1 = 0
    lost_h2 = 0
    lost_h3 = 0

    for _ in range(n_packets):
        r = rng.random()
        if r < c1:
            if rng.random() < l1:
                lost_total += 1
                lost_h1 += 1
        elif r < c2:
            if rng.random() < l2:
                lost_total += 1
                lost_h2 += 1
        else:
            if rng.random() < l3:
                lost_total += 1
                lost_h3 += 1

    return lost_total, {
        "P(L) [втрата пакета]": lost_total / n_packets,
        "P(H1|L) [Оптоволокно]": lost_h1 / lost_total,
        "P(H2|L) [Wi-Fi]": lost_h2 / lost_total,
        "P(H3|L) [Mobile 5G]": lost_h3 / lost_total,
    }


def main() -> None:
    theory = theoretical_packet_loss()
    lost_count, stats = simulate_packet_loss(N_PACKETS, SEED)

    print("=== Блок 2. Варіант 6: Аналіз причин втрати мережевих пакетів ===")
    print(f"Кількість пакетів N = {N_PACKETS}, втрачено пакетів M(L) = {lost_count}, seed = {SEED}")
    print(f"{'Подія':<25} {'Теоретична':>12} {'Статистична':>13} {'Похибка':>11}")
    for key in theory:
        p_t = theory[key]
        w_s = stats[key]
        err = abs(w_s - p_t)
        print(f"{key:<25} {p_t:>12.6f} {w_s:>13.6f} {err:>11.6f}")

    post_sum = (
        stats["P(H1|L) [Оптоволокно]"]
        + stats["P(H2|L) [Wi-Fi]"]
        + stats["P(H3|L) [Mobile 5G]"]
    )
    print()
    print(f"Перевірка повної групи апостеріорних гіпотез: ΣW(Hi|L) = {post_sum:.6f}")


if __name__ == "__main__":
    main()
