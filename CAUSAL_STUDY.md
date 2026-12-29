# Experiment 02 — When "doubly robust" is not a guarantee

## Question

Under known treatment-effect truth, how do raw differences, outcome regression, inverse-probability weighting and cross-fitted augmented inverse-probability weighting (AIPW) behave when confounding is measured, models are coarsened, overlap is weak or confounding is unmeasured? Does accurate estimation of the population average treatment effect (ATE) imply a good heterogeneous treatment policy?

The design was fixed before scoring results. All input records are independently generated, not based on people or customer records. This is a deliberately small discrete-covariate simulation, not a claim of novel causal methodology, human treatment recommendations, or universal performance. Method reference: Chernozhukov et al., [Double/debiased machine learning for treatment and structural parameters](https://doi.org/10.1111/ectj.12097); we use a simple cross-fitted orthogonal ATE score, not the article's full high-dimensional asymptotic experiment.

## Protocol

- Three independent equiprobable binary observed covariates and one independent hidden binary variable. Additive continuous outcome; treatment effect = 1 + 0.8 X1 + 1.8 X3. True population ATE = 1.0. Noise is independent Gaussian with standard deviation 2.
- Four regimes: randomized treatment; measured logistic confounding; weak overlap (2.5× logistic slope); hidden confounding (the unobserved variable affects treatment and baseline outcome). All regimes share the population ATE. Read the exact DGP in `causal_study.py`.
- Sample sizes 500 and 2,000, 80 independent deterministic seeds per regime/size: 640 datasets, 800,000 observations. The methods and specifications use paired datasets. The configuration-level runs are not independent of one another.
- Two fixed disjoint folds per dataset. Each held-out row's fitted propensity and two response means are learned only on the opposite fold. The raw difference uses the full sample. Discrete cell rates are smoothed with Beta(1,1); cell outcome means back off to the training arm mean when a treatment cell is empty. That fallback is explicitly counted.
- Compare full feature specifications with omission of X1 in propensity, in outcome, or in both. Main clipping level 0.01; additional 0.05 and 0.10 for full weak-overlap models only. No tuning after seeing target estimates.
- AIPW is the mean of m1(x) − m0(x) + A (Y − m1(x))/p(x) − (1−A)(Y−m0(x))/(1−p(x)). IPW uses normalized Hájek means; outcome regression averages m1−m0. Estimate bias, RMSE, Monte Carlo SE of mean bias; empirically measure AIPW nominal 95% Wald interval coverage using variability of held-out AIPW scores. These are approximate intervals, not guaranteed finite-sample coverage.
- Evaluate learned policies separately: treat when fitted conditional response difference exceeds cost 1.25 in arbitrary units. Compute population expected net value of each fold's policy across the eight equally probable covariate states using known true treatment effects, never individual observed outcomes. Oracle regret = oracle expected net value minus fitted policy expected net value. Treat-none regret 0.775; treat-all regret 1.025. This is not a causal policy evaluation from observational data.

## Actual results

All 2,880 specification runs completed. Full machine-readable results, including failure collection and all smaller-sample/sensitivity cells, are in [causal_results.json](causal_results.json). At n=2,000:

| Regime (full specification, clipping 0.01) | Naive RMSE | Outcome RMSE | IPW RMSE | AIPW RMSE | AIPW coverage | Mean policy regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Randomized | 0.169 | 0.109 | 0.131 | 0.109 | 95.0% | 0.002 |
| Measured confounding | 1.694 | 0.130 | 0.159 | 0.135 | 96.3% | 0.016 |
| Weak overlap | 3.159 | 0.773 | 0.457 | 0.586 | 68.8% | 0.346 |
| Hidden confounding | 3.576 | 2.995 | 3.011 | 3.001 | 0.0% | 0.732 |

In measured confounding, propensity coarsening produced IPW RMSE 2.672 but AIPW RMSE 0.128; outcome coarsening produced outcome RMSE 2.691 but AIPW RMSE 0.164. Coarsening both yielded AIPW RMSE 2.690. The outcome-coarsened policy had regret 0.561 despite modest AIPW estimation error. Thus good estimation of an average need not establish good personalized decisions.

Weak overlap: full AIPW RMSE increased from 0.586 at clipping 0.01 to 0.719 at clipping 0.05 and 0.745 at clipping 0.10, despite treated/control ESS increasing from approximately 187/139 to 516/601 and 583/737. Empirical coverage fell from 68.8% to 13.8% and 7.5%. The full weak-overlap outcome fallback fraction was about 13.4%; missing strata and model smoothing make this deliberately adverse rather than an asymptotic ideal. Clipping trades bias and variance; increasing ESS is not itself evidence of valid ATE estimation.

Hidden confounding cannot be fixed merely by fitting more accurately to the available covariates: full AIPW mean bias was +2.997, with zero covered intervals in 80 replicates at n=2,000. This is one synthetic DGP, not a universal impossibility result.

Coverage is estimated from 80 replications per cell; at nominal 95%, Monte Carlo standard error is about 2.4 percentage points. The plug-in standard error becomes zero at observed coverage 0 or 1, which is not certainty about population coverage. Wilson binomial intervals are also reported for each cell. Paired estimates are correlated, and these results are descriptive, not formal superiority tests. Raw rows are regenerated deterministically; no third-party data or packages. Exact simulation and method definitions are in code, not private or commercial system evidence.

## Reproduce

Python 3.10+, standard library only.

```bash
python -m unittest -v
python causal_study.py
python causal_study.py --replicates 4
python verify_causal.py
```

The complete default run takes roughly a minute on the development CPU; runtime varies by machine and concurrent load. Nine new regression tests passed in Python 3.12, and the default run recorded no failed configurations. The benchmark is limited to simulated i.i.d. discrete confounders, additive effects, binary treatment and known truth. It does not validate identification in real-world data, continuous instruments, sequential decisions, high-dimensional estimators, policy fairness, or inference under interference.

Original independent research implementation, docs and generated results; MIT project license applies. No copyrighted third-party code or data is incorporated.
