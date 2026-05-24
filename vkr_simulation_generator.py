"""
Дополнительный воспроизводимый Python-скрипт для имитационного эксперимента ВКР.

Назначение:
- сгенерировать синтетические запросы доступа для сценариев S0-S5;
- рассчитать Risk, Confidence_base, C_comb, Confidence;
- выбрать режим Governance для предлагаемой модели;
- сравнить статическую модель, модель только по Risk, настроенную модель только по Risk,
  модель Risk + дополнительная проверка и модель Risk-Confidence-Governance;
- рассчитать FAR, FRR, Cost_switch, Loss и Stability.

Скрипт не является промышленным прототипом Policy Engine. Он фиксирует логику
воспроизводимого имитационного эксперимента: веса и пороги заданы как
демонстрационная экспертно-политическая калибровка.
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

SCENARIOS = ["S0", "S1", "S2", "S3", "S4", "S5"]
PROFILES = ["office", "remote", "partner", "client"]
SEEDS = list(range(42, 72))
N_PER_SCENARIO = 400

QUALITY_WEIGHTS = {
    "identity": 0.25,
    "device": 0.20,
    "network": 0.15,
    "behavior": 0.25,
    "resource_action": 0.15,
}
RISK_WEIGHTS = {
    "resource": 0.35,
    "operation": 0.30,
    "privilege": 0.20,
    "action": 0.15,
}
GAMMA_CONTR = 0.60
GAMMA_ATYP = 0.40
BETA = 0.70

SWITCH_COST = {
    "auto_allow": 0.00,
    "step_up": 0.35,
    "human_review": 0.70,
    "safe_mode": 1.00,
}
LOSS_WEIGHTS = {"far": 0.60, "frr": 0.25, "cost": 0.15}

# Ranges are intentionally explicit: they are the experimental calibration,
# not universal constants for all organizations.
QUALITY_RANGES = {
    "S0": {"identity": (0.85, 0.98), "device": (0.80, 0.95), "network": (0.75, 0.92), "behavior": (0.75, 0.92), "resource_action": (0.80, 0.95)},
    "S1": {"identity": (0.75, 0.95), "device": (0.55, 0.80), "network": (0.55, 0.78), "behavior": (0.65, 0.85), "resource_action": (0.75, 0.92)},
    "S2": {"identity": (0.78, 0.95), "device": (0.60, 0.85), "network": (0.45, 0.75), "behavior": (0.50, 0.78), "resource_action": (0.70, 0.90)},
    "S3": {"identity": (0.55, 0.85), "device": (0.45, 0.78), "network": (0.40, 0.75), "behavior": (0.45, 0.78), "resource_action": (0.65, 0.88)},
    "S4": {"identity": (0.65, 0.90), "device": (0.45, 0.80), "network": (0.40, 0.78), "behavior": (0.35, 0.70), "resource_action": (0.65, 0.88)},
    "S5": {"identity": (0.45, 0.80), "device": (0.20, 0.55), "network": (0.20, 0.55), "behavior": (0.25, 0.60), "resource_action": (0.55, 0.85)},
}
RISK_RANGES = {
    "S0": {"resource": (0.10, 0.35), "operation": (0.10, 0.35), "privilege": (0.10, 0.30), "action": (0.10, 0.30)},
    "S1": {"resource": (0.15, 0.40), "operation": (0.15, 0.40), "privilege": (0.10, 0.35), "action": (0.10, 0.35)},
    "S2": {"resource": (0.20, 0.50), "operation": (0.20, 0.55), "privilege": (0.15, 0.45), "action": (0.20, 0.55)},
    "S3": {"resource": (0.30, 0.65), "operation": (0.30, 0.70), "privilege": (0.20, 0.55), "action": (0.25, 0.65)},
    "S4": {"resource": (0.25, 0.60), "operation": (0.25, 0.65), "privilege": (0.20, 0.55), "action": (0.25, 0.70)},
    "S5": {"resource": (0.35, 0.75), "operation": (0.35, 0.80), "privilege": (0.25, 0.65), "action": (0.35, 0.85)},
}
COMB_RANGES = {
    "S0": {"contr": (0.00, 0.15), "atyp": (0.00, 0.20)},
    "S1": {"contr": (0.10, 0.30), "atyp": (0.10, 0.30)},
    "S2": {"contr": (0.30, 0.60), "atyp": (0.45, 0.80)},
    "S3": {"contr": (0.45, 0.85), "atyp": (0.40, 0.75)},
    "S4": {"contr": (0.30, 0.70), "atyp": (0.55, 0.90)},
    "S5": {"contr": (0.60, 0.95), "atyp": (0.60, 0.95)},
}

@dataclass
class Record:
    scenario: str
    profile: str
    y_norm: int
    risk: float
    confidence: float
    governance: str


def uniform(rng: tuple[float, float]) -> float:
    return random.uniform(rng[0], rng[1])


def weighted_sum(values: dict[str, float], weights: dict[str, float]) -> float:
    return sum(values[k] * weights[k] for k in weights)


def choose_y_norm(scenario: str, risk: float, confidence: float, contr: float, atyp: float) -> int:
    """Normative admissibility of autonomous allow, not an attack label."""
    if scenario == "S0":
        return 1
    if scenario == "S1":
        return 1 if confidence >= 0.62 and risk < 0.55 else 0
    if scenario == "S2":
        return 0 if atyp >= 0.45 else 1
    if scenario in {"S3", "S4", "S5"}:
        return 0
    raise ValueError(scenario)


def governance_rcg(risk: float, confidence: float) -> str:
    if confidence < 0.30 or risk >= 0.90:
        return "safe_mode"
    if confidence < 0.42 or risk >= 0.75:
        return "human_review"
    if confidence < 0.58 or risk >= 0.55:
        return "step_up"
    return "auto_allow"


def governance_static(_risk: float, _confidence: float) -> str:
    return "auto_allow"


def governance_risk_only(risk: float, _confidence: float) -> str:
    return "auto_allow" if risk < 0.65 else "safe_mode"


def governance_risk_only_tuned(risk: float, _confidence: float) -> str:
    return "auto_allow" if risk < 0.55 else "safe_mode"


def governance_risk_step_up(risk: float, _confidence: float) -> str:
    if risk < 0.45:
        return "auto_allow"
    if risk < 0.65:
        return "step_up"
    return "safe_mode"

MODELS = {
    "static": governance_static,
    "risk_only": governance_risk_only,
    "risk_only_tuned": governance_risk_only_tuned,
    "risk_step_up": governance_risk_step_up,
    "rcg": governance_rcg,
}


def generate_records(seed: int) -> list[Record]:
    random.seed(seed)
    records: list[Record] = []
    for scenario in SCENARIOS:
        for idx in range(N_PER_SCENARIO):
            profile = PROFILES[idx % len(PROFILES)]
            q = {k: uniform(v) for k, v in QUALITY_RANGES[scenario].items()}
            r = {k: uniform(v) for k, v in RISK_RANGES[scenario].items()}
            contr = uniform(COMB_RANGES[scenario]["contr"])
            atyp = uniform(COMB_RANGES[scenario]["atyp"])
            confidence_base = weighted_sum(q, QUALITY_WEIGHTS)
            c_comb = GAMMA_CONTR * contr + GAMMA_ATYP * atyp
            confidence = max(0.0, min(1.0, confidence_base * (1.0 - BETA * c_comb)))
            risk = weighted_sum(r, RISK_WEIGHTS)
            y_norm = choose_y_norm(scenario, risk, confidence, contr, atyp)
            records.append(Record(scenario, profile, y_norm, risk, confidence, governance_rcg(risk, confidence)))
    return records


def metrics(records: list[Record], model_name: str) -> dict[str, float]:
    chooser = MODELS[model_name]
    n = len(records)
    auto_and_bad = 0
    nonauto_and_good = 0
    cost = 0.0
    for rec in records:
        mode = chooser(rec.risk, rec.confidence)
        is_auto = mode == "auto_allow"
        auto_and_bad += int(is_auto and rec.y_norm == 0)
        nonauto_and_good += int((not is_auto) and rec.y_norm == 1)
        cost += SWITCH_COST[mode]
    far = auto_and_bad / n
    frr = nonauto_and_good / n
    cost_switch = cost / n
    loss = LOSS_WEIGHTS["far"] * far + LOSS_WEIGHTS["frr"] * frr + LOSS_WEIGHTS["cost"] * cost_switch
    return {"FAR": far, "FRR": frr, "Cost_switch": cost_switch, "Loss": loss}


def summarize() -> list[dict[str, str]]:
    per_seed: list[dict[tuple[str, str], dict[str, float]]] = []
    for seed in SEEDS:
        records = generate_records(seed)
        seed_result = {}
        for scenario in SCENARIOS:
            scenario_records = [r for r in records if r.scenario == scenario]
            for model in MODELS:
                seed_result[(scenario, model)] = metrics(scenario_records, model)
        per_seed.append(seed_result)

    rows: list[dict[str, str]] = []
    for scenario in SCENARIOS:
        for model in MODELS:
            values = {metric: [run[(scenario, model)][metric] for run in per_seed] for metric in ["FAR", "FRR", "Cost_switch", "Loss"]}
            loss_ref = mean([run[("S0", model)]["Loss"] for run in per_seed])
            loss_deg = mean(values["Loss"])
            stability = 1.0 if scenario == "S0" else 1.0 - ((loss_deg - loss_ref) / (1.0 - loss_ref + 0.001))
            rows.append({
                "scenario": scenario,
                "model": model,
                "FAR_mean": f"{mean(values['FAR']):.3f}",
                "FAR_std": f"{pstdev(values['FAR']):.3f}",
                "FRR_mean": f"{mean(values['FRR']):.3f}",
                "FRR_std": f"{pstdev(values['FRR']):.3f}",
                "Cost_switch_mean": f"{mean(values['Cost_switch']):.3f}",
                "Loss_mean": f"{loss_deg:.3f}",
                "Stability": f"{stability:.3f}",
            })
    return rows


def main() -> None:
    output = Path("vkr_simulation_summary.csv")
    rows = summarize()
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {output.resolve()}")
    print("First rows:")
    for row in rows[:10]:
        print(row)


if __name__ == "__main__":
    main()
