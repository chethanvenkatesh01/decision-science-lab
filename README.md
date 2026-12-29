# Decision Science Lab

**Experiment 01 · Forecast accuracy is not decision quality**

A reproducible demonstration of the classical single-period newsvendor problem. The experiment compares forecast-derived stocking decisions under asymmetric shortage and surplus costs, using an independently generated synthetic demand distribution.

## Why this matters

A point forecast minimizing prediction error is not necessarily the quantity minimizing business loss. Under a shortage cost of C_u and a surplus cost of C_o, the empirical cost-minimizing quantity is a quantile with probability C_u / (C_u + C_o), rather than necessarily the mean or median.

## Reproduce

Python 3.10+; standard library only.

```bash
python -m unittest -v
python lab.py
python lab.py --seed 1729 --train-n 2000 --test-n 5000
```

## Experiment

- Training: 2,000 synthetic independent periods, fixed seed 1729.
- Test: 5,000 independently drawn periods from each of two distributions; seeds 1730 and 1731.
- The stationary distribution is a mixture of two Gaussian components rounded and truncated at zero. The shifted scenario raises both component centers by eight units and increases the upper component weight from 18% to 30%.
- Policies are fixed using training observations only: rounded mean, empirical median, and empirical cost quantile.
- Each policy uses identical test draws within a scenario. Costs are abstract units per period, not currency.

### Observed mean realized cost

Lower is better. Results are rounded for readability; complete output is in [results.json](results.json).

| Test scenario | Shortage:surplus | Mean policy | Median policy | Cost quantile |
| --- | ---: | ---: | ---: | ---: |
| stationary | 1:1 | 22.73 | 21.70 | 21.70 |
| shifted | 1:1 | 26.83 | 29.39 | 29.39 |
| stationary | 3:1 | 45.87 | 51.80 | 43.83 |
| shifted | 3:1 | 69.41 | 82.52 | 59.37 |
| stationary | 5:1 | 69.00 | 81.91 | 56.05 |
| shifted | 5:1 | 111.98 | 135.66 | 68.40 |
| stationary | 1:3 | 45.04 | 34.98 | 29.62 |
| shifted | 1:3 | 37.91 | 35.02 | 38.64 |

For stationary demand at a 5:1 cost ratio, the median diagnoses absolute prediction error better (MAE 21.70 versus 40.41), while the cost-quantile decision produces a lower realized cost (56.05 versus 81.91). Under distribution shift with a 1:3 cost ratio, the cost quantile performs worse than the median; a theoretically correct objective does not protect against distribution misspecification.

## Evaluation boundary

This is a classical, illustrative synthetic workload, not a novel predictive method, commercial benchmark, customer case study or operational recommendation. It uses a single fixed seed and no external data; it does not model lead times, stockout censoring, multiperiod inventory, joint constraints or uncertain unit costs. A separate, larger causal-estimation and policy-regret experiment is documented below.

The regression suite covers exact empirical optimality, deterministic reproduction, input validation, cost accounting and train-only policy selection. All six tests passed in a local Python 3.14.2 run.

## Provenance

Original standalone implementation; no proprietary software or data. Mathematical method: classical newsvendor critical-fractile rule. No third-party runtime packages.

## Experiment 02 · Causal estimation and heterogeneous decision regret

[Full protocol, numerical results and limitations](CAUSAL_STUDY.md) · [Result fixture](causal_results.json)

A fixed known-truth simulation across four confounding/overlap regimes, 640 independently seeded datasets and 2,880 specification runs compares raw differences, outcome regression, normalized IPW and cross-fitted AIPW. Measured confounding with one coarsened nuisance can retain low AIPW error, while weak overlap and hidden confounding undermine estimation and interval coverage. Good ATE estimation does not guarantee a good treatment policy. These are controlled synthetic experiments rather than claims about human treatments or commercial systems.

```bash
python causal_study.py
python verify_causal.py
```

