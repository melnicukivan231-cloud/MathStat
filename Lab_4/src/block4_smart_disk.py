"""
Практична робота № 7-8: Формула повної ймовірності та формула Байєса
в ймовірнісній класифікації та діагностиці програмних систем.
Блок 4. Професійні комплексні задачі.
Варіант 6: Прогнозування відмови диска за SMART-метриками.

Умова:
    P(H1) = 0.01 (диск відмовить протягом місяця), P(H2) = 0.99 (справний)
    P(A|H1) = 0.80 (SMART-помилка на диску, що відмовляє)
    P(A|H2) = 0.02 (хибна SMART-помилка на справному диску)
    Симуляція: N = 100 000 дисків у дата-центрі.

Теоретичні значення:
    P(A)    = 0.01*0.80 + 0.99*0.02 = 0.0278
    P(H1|A) = 0.0080 / 0.0278 = 40/139 ≈ 0.287770
    P(H2|A) = 0.0198 / 0.0278 = 99/139 ≈ 0.712230
    P(H1|not A) = 0.0020 / 0.9722 ≈ 0.002057

Виконав: Мельничук І. А., гр. ТР-25-1, Варіант №6.
"""

from __future__ import annotations

import random
from typing import Dict, Tuple

SEED = 42
N_DISKS = 100_000
P_FAIL = 0.01
P_SMART_GIVEN_FAIL = 0.80
P_SMART_GIVEN_OK = 0.02


def theoretical_smart() -> Dict[str, float]:
    """Обчислює точні байєсівські ймовірності для моделі SMART-діагностики."""
    p_ok = 1.0 - P_FAIL
    p_a = P_FAIL * P_SMART_GIVEN_FAIL + p_ok * P_SMART_GIVEN_OK
    p_not_a = 1.0 - p_a
    return {
        "P(A) [SMART-помилка]": p_a,
        "P(H1|A) [Відмова | SMART]": (P_FAIL * P_SMART_GIVEN_FAIL) / p_a,
        "P(H2|A) [Хибна тривога]": (p_ok * P_SMART_GIVEN_OK) / p_a,
        "P(H1|not A) [Раптова відмова]": (P_FAIL * (1.0 - P_SMART_GIVEN_FAIL)) / p_not_a,
    }


def simulate_datacenter_disks(
    n_disks: int = N_DISKS,
    seed: int = SEED,
) -> Tuple[Dict[str, int], Dict[str, float]]:
    """Симулює роботу та превентивну заміну N дисків у дата-центрі за SMART."""
    rng = random.Random(seed)
    tp = fp = tn = fn = 0

    for _ in range(n_disks):
        will_fail = rng.random() < P_FAIL
        smart_alert = rng.random() < (P_SMART_GIVEN_FAIL if will_fail else P_SMART_GIVEN_OK)

        if will_fail and smart_alert:
            tp += 1
        elif (not will_fail) and smart_alert:
            fp += 1
        elif (not will_fail) and (not smart_alert):
            tn += 1
        else:
            fn += 1

    alerts = tp + fp
    no_alerts = tn + fn
    counts = {"TP": tp, "FP": fp, "TN": tn, "FN": fn, "Replaced": alerts}
    stats = {
        "P(A) [SMART-помилка]": alerts / n_disks,
        "P(H1|A) [Відмова | SMART]": tp / alerts,
        "P(H2|A) [Хибна тривога]": fp / alerts,
        "P(H1|not A) [Раптова відмова]": fn / no_alerts,
    }
    return counts, stats


def main() -> None:
    theory = theoretical_smart()
    counts, stats = simulate_datacenter_disks(N_DISKS, SEED)

    print("=== Блок 4. Варіант 6: Прогнозування відмови диска за SMART-метриками ===")
    print(f"Дата-центр: N = {N_DISKS} дисків, seed = {SEED}")
    print(
        f"Замінено за SMART: {counts['Replaced']} "
        f"(TP={counts['TP']} виправданих, FP={counts['FP']} справних); "
        f"пропущено відмов FN={counts['FN']}"
    )
    print(f"{'Показник':<32} {'Теоретична':>12} {'Статистична':>13} {'Похибка':>11}")
    for key in theory:
        p_t = theory[key]
        w_s = stats[key]
        err = abs(w_s - p_t)
        print(f"{key:<32} {p_t:>12.6f} {w_s:>13.6f} {err:>11.6f}")

    rel_err = (
        abs(stats["P(H1|A) [Відмова | SMART]"] - theory["P(H1|A) [Відмова | SMART]"])
        / theory["P(H1|A) [Відмова | SMART]"]
        * 100
    )
    print()
    print(f"Відносна похибка оцінки P(H1|A): {rel_err:.2f}%")


if __name__ == "__main__":
    main()
