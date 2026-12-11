"""
Практична робота № 3-4: Комбінаторні моделі та розрахунок ймовірностей у програмних системах.
Блок 4. Професійні задачі інженерії програмного забезпечення.
Варіант 6: Матриця ролей RBAC.

Умова:
    Користувачу випадково призначаються 3 ролі з 8 доступних у системі (|Ω| = C(8, 3) = 56).
    Для виконання адмін-дії потрібна одночасна наявність ролей Admin та SecurityAuditor.
    Теоретична ймовірність надання доступу: P = C(6, 1) / C(8, 3) = 6 / 56 ≈ 0.107143.
    Кількість симуляцій: N = 50 000 користувачів.

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import math
import random
from typing import Dict, Tuple

SEED = 42
N_USERS = 50_000
ROLES_PER_USER = 3

ROLES: Tuple[str, ...] = (
    "Admin",
    "SecurityAuditor",
    "Developer",
    "QAEngineer",
    "DevOps",
    "Analyst",
    "Support",
    "Viewer",
)
REQUIRED_ROLES = {"Admin", "SecurityAuditor"}


def theoretical_rbac_probabilities() -> Dict[str, float]:
    """Обчислює точні ймовірності надання та відмови в адмін-доступі."""
    total_combinations = math.comb(len(ROLES), ROLES_PER_USER)  # C(8, 3) = 56
    favorable = math.comb(
        len(ROLES) - len(REQUIRED_ROLES),
        ROLES_PER_USER - len(REQUIRED_ROLES),
    )  # C(6, 1) = 6
    p_grant = favorable / total_combinations
    p_deny = 1.0 - p_grant
    return {"Доступ надано": p_grant, "Доступ заборонено": p_deny}


def simulate_rbac(
    n_users: int = N_USERS,
    seed: int = SEED,
) -> Tuple[int, Dict[str, float]]:
    """Моделює випадкове призначення 3 ролей для n_users користувачів."""
    rng = random.Random(seed)
    granted = 0

    for _ in range(n_users):
        assigned = set(rng.sample(ROLES, ROLES_PER_USER))
        if REQUIRED_ROLES.issubset(assigned):
            granted += 1

    w_grant = granted / n_users
    w_deny = 1.0 - w_grant
    return granted, {"Доступ надано": w_grant, "Доступ заборонено": w_deny}


def main() -> None:
    theory = theoretical_rbac_probabilities()
    granted_count, stats = simulate_rbac(N_USERS, SEED)

    print("=== Блок 4. Варіант 6: Матриця ролей RBAC ===")
    print(
        f"Усього ролей = {len(ROLES)}, призначається = {ROLES_PER_USER}, "
        f"|Ω| = C(8, 3) = {math.comb(8, 3)}, N = {N_USERS}, seed = {SEED}"
    )
    print(f"Обов'язкові ролі: {', '.join(sorted(REQUIRED_ROLES))}")
    print(f"{'Подія':<20} {'Теоретична':>14} {'Статистична':>14} {'Похибка':>12}")
    for event in ("Доступ надано", "Доступ заборонено"):
        p_t = theory[event]
        w_s = stats[event]
        err = abs(w_s - p_t)
        print(f"{event:<20} {p_t:>14.6f} {w_s:>14.6f} {err:>12.6f}")

    rel_err = abs(stats["Доступ надано"] - theory["Доступ надано"]) / theory["Доступ надано"] * 100
    print()
    print(f"Користувачів з адмін-доступом: {granted_count} із {N_USERS}")
    print(f"Відносна похибка оцінки P(Доступ надано): {rel_err:.2f}%")


if __name__ == "__main__":
    main()
