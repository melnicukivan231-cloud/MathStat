"""
Практична робота № 1-2: Моделювання випадкових подій засобами програмування.
Блок 2. Класична ймовірність та операції над подіями.
Варіант 6: Одна карта з колоди 52 карти.

Події:
    A = «туз»
    B = «пікова карта»
    A ∩ B = «туз пік»
    A ∪ B = «туз або пікова карта»
    not A = «не туз»

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from typing import Dict, List, Tuple

SEED = 42
DEFAULT_TRIALS = 100_000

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
    """Формує повну стандартну колоду з 52 карт (масть, ранг)."""
    return [(suit, rank) for suit in SUITS for rank in RANKS]


def theoretical_probabilities() -> Dict[str, float]:
    """Повертає точні класичні ймовірності для Варіанта 6 (|Ω| = 52)."""
    return {
        "A": 4 / 52,
        "B": 13 / 52,
        "A and B": 1 / 52,
        "A or B": 16 / 52,
        "not A": 48 / 52,
    }


def simulate_card_draws(
    n_trials: int = DEFAULT_TRIALS,
    seed: int = SEED,
) -> Dict[str, float]:
    """Моделює N незалежних витягувань однієї карти з колоди на 52 карти."""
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
        suit, rank = rng.choice(deck)
        is_ace = rank == "A"
        is_spade = suit == "Піки"

        if is_ace:
            counts["A"] += 1
        else:
            counts["not A"] += 1

        if is_spade:
            counts["B"] += 1
        if is_ace and is_spade:
            counts["A and B"] += 1
        if is_ace or is_spade:
            counts["A or B"] += 1

    return {event: count / n_trials for event, count in counts.items()}


def main() -> None:
    theory = theoretical_probabilities()
    stats = simulate_card_draws(DEFAULT_TRIALS, SEED)

    print("=== Блок 2. Варіант 6: Одна карта з колоди 52 карти ===")
    print(f"Кількість випробувань N = {DEFAULT_TRIALS}, |Ω| = 52, seed = {SEED}")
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
    print(f"Різниця |W(not A) - (1-W(A))|  = {abs(stats['not A'] - comp_from_a):.6e}")
    print(
        f"Перевірка додавання: W(A) + W(B) - W(A and B) = {union_check:.6f} "
        f"(W(A or B) = {stats['A or B']:.6f})"
    )


if __name__ == "__main__":
    main()
