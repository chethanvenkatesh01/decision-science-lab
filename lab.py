"""A clean-room, synthetic newsvendor experiment (Python standard library)."""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from dataclasses import asdict, dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class Costs:
    shortage: float
    surplus: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.shortage, self.surplus)):
            raise ValueError("costs must be finite and positive")

    @property
    def fractile(self) -> float:
        return self.shortage / (self.shortage + self.surplus)


@dataclass(frozen=True)
class Outcome:
    quantity: int
    mean_cost: float
    mean_absolute_error: float
    shortage_rate: float
    mean_shortage_units: float
    mean_surplus_units: float


def quantity_quantile(train: Sequence[int], probability: float) -> int:
    if not train or not 0 < probability <= 1:
        raise ValueError("nonempty history and probability in (0,1] required")
    if any(x < 0 for x in train):
        raise ValueError("demand must be nonnegative")
    ordered = sorted(train)
    return ordered[math.ceil(probability * len(ordered)) - 1]


def quantity_mean(train: Sequence[int]) -> int:
    if not train or any(x < 0 for x in train):
        raise ValueError("nonempty nonnegative history required")
    return math.floor(statistics.mean(train) + .5)


def evaluate(quantity: int, demand: Sequence[int], costs: Costs) -> Outcome:
    if quantity < 0 or not demand or any(x < 0 for x in demand):
        raise ValueError("nonnegative quantity and nonempty nonnegative demand required")
    shortage = [max(d - quantity, 0) for d in demand]
    surplus = [max(quantity - d, 0) for d in demand]
    return Outcome(
        quantity=quantity,
        mean_cost=statistics.mean(a * costs.shortage + b * costs.surplus
                                  for a, b in zip(shortage, surplus)),
        mean_absolute_error=statistics.mean(a + b for a, b in zip(shortage, surplus)),
        shortage_rate=sum(x > 0 for x in shortage) / len(demand),
        mean_shortage_units=statistics.mean(shortage),
        mean_surplus_units=statistics.mean(surplus),
    )


def synthetic_demand(seed: int, count: int, shifted: bool = False) -> list[int]:
    if count < 1:
        raise ValueError("count must be positive")
    rng = random.Random(seed)
    result = []
    for _ in range(count):
        peak = rng.random() < (.30 if shifted else .18)
        center = (145 if peak else 80) + (8 if shifted else 0)
        result.append(max(0, round(rng.gauss(center, 15))))
    return result


def run(seed: int = 1729, train_n: int = 2000, test_n: int = 5000) -> dict:
    train = synthetic_demand(seed, train_n)
    # Different seeds prevent reusing observations. Policies use training only.
    samples = {
        "stationary": synthetic_demand(seed + 1, test_n),
        "shifted": synthetic_demand(seed + 2, test_n, shifted=True),
    }
    rows = []
    for costs in (Costs(1, 1), Costs(3, 1), Costs(5, 1), Costs(1, 3)):
        choices = {
            "mean": quantity_mean(train),
            "median": quantity_quantile(train, .5),
            "cost_quantile": quantity_quantile(train, costs.fractile),
        }
        for scenario, demand in samples.items():
            for policy, q in choices.items():
                rows.append({"scenario": scenario, "policy": policy,
                             "costs": asdict(costs), "fractile": costs.fractile,
                             **asdict(evaluate(q, demand, costs))})
    return {"seed": seed, "train_n": train_n, "test_n_per_scenario": test_n,
            "units": "synthetic demand units and abstract cost units per period",
            "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--train-n", type=int, default=2000)
    parser.add_argument("--test-n", type=int, default=5000)
    args = parser.parse_args()
    print(json.dumps(run(args.seed, args.train_n, args.test_n), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
