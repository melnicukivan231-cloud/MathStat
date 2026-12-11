"""
Практична робота № 3-4: Комбінаторні моделі та розрахунок ймовірностей у програмних системах.
Блок 2. Класична комбінаторна ймовірність за варіантом.
Варіант 6: Вибір карт контролю доступу (комбінації C(52, 4) = 270 725).

Події:
    A = «усі 4 карти однієї масті»
    B = «серед 4 карт є хоча б один туз»
    A ∩ B = «усі 4 однієї масті та серед них є туз цієї масті»
    A ∪ B = «усі 4 однієї масті або є хоча б один туз»
    not A = «не всі 4 карти однієї масті»

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Tuple

SEED = 42
N_TRIALS = 100_000

SUITS: Tuple[str, ...] = ("Піки", "Черви", "Бубни", "Трефи")
RANKS: Tuple[str, ...] = (
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "J",
    "Q",
    "K",
    "A",
)


def create_deck() -> List[Tuple[str, str]]:
    """Формує повну колоду з 52 унікальних карт (масть, ранг)."""
    return [(suit, rank) for suit in SUITS for rank in RANKS]


def theoretical_probabilities() -> Dict[str, float]:
    """Обчислює точні комбінаторні ймовірності для Варіанта 6."""
    omega = math.comb(52, 4)  # 270 725
    p_a = (4 * math.comb(13, 4)) / omega
    p_b = 1.0 - math.comb(48, 4) / omega
    p_ab = (4 * math.comb(12, 3)) / omega
    p_a_or_b = p_a + p_b - p_ab
    p_not_a = 1.0 - p_a
    return {
        "A": p_a,
        "B": p_b,
        "A and B": p_ab,
        "A or B": p_a_or_b,
        "not A": p_not_a,
    }


def simulate_access_cards(
    n_trials: int = N_TRIALS,
    seed: int = SEED,
) -> Dict[str, float]:
    """Моделює N незалежних виборів 4 карт із 52 без повернення."""
    rng = random.Random(seed)
    deck = create_deck()

    counts = {
        "A": 0,
        "B": 0,
        "A and B": 0,
        "A or B": 0,
        "not A": 0,
    }

    for _ in range(n_trials):
        hand = rng.sample(deck, 4)
        is_a = len({suit for suit, _ in hand}) == 1
        is_b = any(rank == "A" for _, rank in hand)

        if is_a:
            counts["A"] += 1
        else:
            counts["not A"] += 1

        if is_b:
            counts["B"] += 1
        if is_a and is_b:
            counts["A and B"] += 1
        if is_a or is_b:
            counts["A or B"] += 1

    return {event: count / n_trials for event, count in counts.items()}


def main() -> None:
    theory = theoretical_probabilities()
    stats = simulate_access_cards(N_TRIALS, SEED)

    print("=== Блок 2. Варіант 6: Вибір 4 карт контролю доступу з 52 ===")
    print(f"|Ω| = C(52, 4) = {math.comb(52, 4)}, N = {N_TRIALS}, seed = {SEED}")
    print(f"{'Подія':<12} {'Теоретична':>14} {'Статистична':>14} {'Похибка':>12}")
    for event in ("A", "B", "A and B", "A or B", "not A"):
        p_t = theory[event]
        w_s = stats[event]
        err = abs(w_s - p_t)
        print(f"{event:<12} {p_t:>14.6f} {w_s:>14.6f} {err:>12.6f}")

    comp_from_a = 1.0 - stats["A"]
    union_check = stats["A"] + stats["B"] - stats["A and B"]

    print()
    print(f"Перевірка доповнення: 1 - W(A) = {comp_from_a:.6f}")
    print(f"W(not A)                       = {stats['not A']:.6f}")
    print(
        f"Перевірка додавання: W(A) + W(B) - W(A and B) = {union_check:.6f} "
        f"(W(A or B) = {stats['A or B']:.6f})"
    )


if __name__ == "__main__":
    main()
