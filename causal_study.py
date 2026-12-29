"""Known-truth causal estimation and treatment-policy stress experiment."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import mean, stdev

REGIMES = ("randomized", "measured_confounding", "weak_overlap", "hidden_confounding")
SPECIFICATIONS = {
    "full": ((0, 1), (0, 1, 2)),
    "propensity_coarsened": ((1,), (0, 1, 2)),
    "outcome_coarsened": ((0, 1), (1, 2)),
    "both_coarsened": ((1,), (1, 2)),
}
STATES = tuple(itertools.product((-1, 1), repeat=3))
ESTIMATORS = ("naive", "outcome", "ipw", "aipw")
TRUE_ATE = 1.0
TREATMENT_COST = 1.25
REPLICATES = 80
SIZES = (500, 2000)
FOLDS = 2
BASE_SEED = 389110

@dataclass(frozen=True)
class Row:
    x: tuple[int, int, int]
    a: int
    y: float

def tau(x):
    return 1 + 0.8*x[0] + 1.8*x[2]

def propensity(x, hidden, regime):
    if regime == "randomized":
        return 0.5
    if regime not in REGIMES:
        raise ValueError("invalid regime")
    multiplier = 2.5 if regime == "weak_overlap" else 1.0
    logit = multiplier*(1.3*x[0] + 0.8*x[1] - 0.1)
    if regime == "hidden_confounding":
        logit += 1.6*hidden
    return 1 / (1 + math.exp(-logit))

def simulate(n, seed, regime):
    if n < 20 or regime not in REGIMES:
        raise ValueError("invalid design")
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        x = tuple(rng.choice((-1, 1)) for _ in range(3))
        u = rng.choice((-1, 1))
        a = int(rng.random() < propensity(x, u, regime))
        base = 10 + 2*x[0] - 1.5*x[1] + x[0]*x[1] + 0.5*x[2]
        if regime == "hidden_confounding":
            base += 2.5*u
        y = base + a*tau(x) + rng.gauss(0, 2)
        rows.append(Row(x, a, y))
    return rows

def key(x, features):
    return tuple(x[i] for i in features)

class Nuisances:
    """Saturated empirical cells, Beta(1,1) propensity smoothing; arm-mean fallback."""
    def __init__(self, training, p_features, m_features):
        self.p_features = p_features
        self.m_features = m_features
        counts = defaultdict(lambda: [0, 0])
        outcomes = defaultdict(lambda: [0.0, 0])
        arms = defaultdict(lambda: [0.0, 0])
        for row in training:
            pkey = key(row.x, p_features)
            counts[pkey][0] += row.a
            counts[pkey][1] += 1
            okey = (key(row.x, m_features), row.a)
            outcomes[okey][0] += row.y
            outcomes[okey][1] += 1
            arms[row.a][0] += row.y
            arms[row.a][1] += 1
        self.p = {k: (v[0]+1)/(v[1]+2) for k,v in counts.items()}
        self.outcomes = {k: v[0]/v[1] for k,v in outcomes.items()}
        if set(arms) != {0,1}:
            raise ValueError("a training fold contains only one treatment arm")
        self.arms = {k: v[0]/v[1] for k,v in arms.items()}

    def predict(self, x, clip):
        raw = self.p.get(key(x, self.p_features), 0.5)
        p = min(1-clip, max(clip, raw))
        mk = key(x, self.m_features)
        m0, m1 = (self.outcomes.get((mk, a), self.arms[a]) for a in (0, 1))
        missing = int((mk,0) not in self.outcomes) + int((mk,1) not in self.outcomes)
        return p, m0, m1, int(raw != p), missing

def policy_regret(model, clip):
    oracle = mean(max(0.0, tau(x)-TREATMENT_COST) for x in STATES)
    value = mean((tau(x)-TREATMENT_COST)*int(m1-m0 > TREATMENT_COST)
                 for x in STATES for _, m0, m1, _, _ in [model.predict(x, clip)])
    return oracle-value

def ess(weights):
    square = sum(w*w for w in weights)
    return sum(weights)**2 / square if square else 0.0

def evaluate(rows, specification, clip=0.01):
    if specification not in SPECIFICATIONS or not 0 < clip < 0.5:
        raise ValueError("invalid specification or clip")
    p_feat, m_feat = SPECIFICATIONS[specification]
    if len(rows) < 20:
        raise ValueError("insufficient observations")
    scores, outcomes, wt, wc, yt, yc = [], [], [], [], [], []
    regrets = []
    clipped, fallback = 0, 0
    # Independent simulations are exchangeable; folds are fixed by alternating row index.
    for f in range(FOLDS):
        train = [r for i,r in enumerate(rows) if i % FOLDS != f]
        held = [r for i,r in enumerate(rows) if i % FOLDS == f]
        model = Nuisances(train, p_feat, m_feat)
        regrets.append(policy_regret(model, clip))
        for row in held:
            p,m0,m1,c,miss = model.predict(row.x,clip)
            clipped += c
            fallback += miss
            outcomes.append(m1-m0)
            t,c0 = row.a/p, (1-row.a)/(1-p)
            wt.append(t)
            wc.append(c0)
            yt.append(t*row.y)
            yc.append(c0*row.y)
            scores.append(m1-m0 + t*(row.y-m1) - c0*(row.y-m0))
    naive = mean(r.y for r in rows if r.a) - mean(r.y for r in rows if not r.a)
    aipw = mean(scores)
    se = stdev(scores)/math.sqrt(len(scores))
    return {
        "naive": naive, "outcome": mean(outcomes),
        "ipw": sum(yt)/sum(wt)-sum(yc)/sum(wc), "aipw": aipw,
        "aipw_standard_error": se,
        "aipw_covered": abs(aipw-TRUE_ATE) <= 1.959963984540054*se,
        "aipw_interval_width": 2*1.959963984540054*se,
        "treated_ess": ess(wt), "control_ess": ess(wc),
        "clip_fraction": clipped/len(rows), "outcome_fallback_fraction": fallback/(2*len(rows)),
        "policy_regret": mean(regrets),
    }

def design_configs(regime):
    yield from ((spec, 0.01) for spec in SPECIFICATIONS)
    if regime == "weak_overlap":
        yield "full", 0.05
        yield "full", 0.10

def summarize(records, regime, n, spec, clip):
    result = {"regime": regime, "n": n, "specification": spec, "clip": clip,
              "replicates": len(records), "estimates": {}}
    for method in ESTIMATORS:
        errors = [r[method]-TRUE_ATE for r in records]
        result["estimates"][method] = {
            "bias": mean(errors), "rmse": math.sqrt(mean(e*e for e in errors)),
            "monte_carlo_se_of_bias": stdev(errors)/math.sqrt(len(errors)) if len(errors)>1 else None,
        }
    for metric in ("aipw_covered","aipw_interval_width","treated_ess","control_ess",
                   "clip_fraction","outcome_fallback_fraction","policy_regret"):
        result[metric] = mean(r[metric] for r in records)
    coverage = result["aipw_covered"]
    n_rep = len(records)
    z = 1.959963984540054
    result["coverage_monte_carlo_se"] = math.sqrt(coverage*(1-coverage)/n_rep)
    denom = 1+z*z/n_rep
    center = (coverage+z*z/(2*n_rep))/denom
    width = z*math.sqrt(coverage*(1-coverage)/n_rep+z*z/(4*n_rep*n_rep))/denom
    result["coverage_wilson_95"] = [max(0.0,center-width),min(1.0,center+width)]
    return result

def run(replicates=REPLICATES, sizes=SIZES):
    if not 2 <= replicates <= 10000 or not sizes or len(sizes)>10 or any(n<20 for n in sizes):
        raise ValueError("invalid experiment grid")
    results, failures = [], []
    for ri,regime in enumerate(REGIMES):
        for si,n in enumerate(sizes):
            records = defaultdict(list)
            for rep in range(replicates):
                seed = BASE_SEED + 100000*ri + 10000*si + rep
                rows = simulate(n,seed,regime)
                for spec,clip in design_configs(regime):
                    try:
                        r = evaluate(rows,spec,clip)
                    except ValueError as exc:
                        failures.append({"regime":regime,"n":n,"replicate":rep,"spec":spec,"clip":clip,"reason":str(exc)})
                        continue
                    records[spec,clip].append(r)
            for spec,clip in design_configs(regime):
                if records[spec,clip]:
                    results.append(summarize(records[spec,clip],regime,n,spec,clip))
    return {
        "protocol": {"replicates_per_cell":replicates,"sizes":list(sizes),"regimes":list(REGIMES),
                     "base_seed":BASE_SEED,"folds":FOLDS,"true_ate":TRUE_ATE,"treatment_cost":TREATMENT_COST},
        "population_oracle_value":mean(max(0,tau(x)-TREATMENT_COST) for x in STATES),
        "treat_none_regret":mean(max(0,tau(x)-TREATMENT_COST) for x in STATES),
        "treat_all_regret":mean(max(0,tau(x)-TREATMENT_COST)-(tau(x)-TREATMENT_COST) for x in STATES),
        "independent_simulated_datasets":replicates*len(sizes)*len(REGIMES),
        "dataset_observations":replicates*sum(sizes)*len(REGIMES),
        "successful_specification_runs":sum(r["replicates"] for r in results),
        "failed_specification_runs":failures,
        "results":results,
    }

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    args=parser.parse_args()
    print(json.dumps(run(args.replicates),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
