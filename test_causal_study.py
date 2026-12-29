import math
import unittest
from statistics import mean
from causal_study import (
    REGIMES, STATES, TRUE_ATE, Nuisances, Row, evaluate, ess, propensity,
    run, simulate, tau, policy_regret, TREATMENT_COST, design_configs,
)

class CausalStudyTests(unittest.TestCase):
    def test_known_population_truth(self):
        self.assertEqual(mean(map(tau,STATES)),TRUE_ATE)
        self.assertEqual(mean(max(0,tau(x)-TREATMENT_COST) for x in STATES),0.775)

    def test_propensity_regimes(self):
        for x in STATES:
            self.assertEqual(propensity(x,1,"randomized"),0.5)
            self.assertTrue(0 < propensity(x,1,"weak_overlap") < 1)
        self.assertGreater(propensity((1,1,1),1,"weak_overlap"),propensity((1,1,1),1,"measured_confounding"))
        self.assertNotEqual(propensity((1,1,1),1,"hidden_confounding"),propensity((1,1,1),-1,"hidden_confounding"))

    def test_simulation_reproducible(self):
        self.assertEqual(simulate(20,66,"randomized"),simulate(20,66,"randomized"))
        self.assertNotEqual(simulate(20,66,"randomized"),simulate(20,67,"randomized"))

    def test_no_outcome_from_held_out_row(self):
        train=[Row((1,1,1),a,10+a) for a in (0,1)]*12
        model=Nuisances(train,(0,1),(0,1,2))
        held=Row((1,1,1),1,99999)
        _,m0,m1,_,missing=model.predict(held.x,0.01)
        self.assertEqual((m0,m1,missing),(10,11,0))
        self.assertNotEqual(m1,held.y)

    def test_exact_recovery_balanced_no_noise(self):
        # Every fold has exactly one observation per treatment and covariate cell.
        rows=[Row(x,a,10+2*x[0]+a*tau(x)) for x in STATES for a in (0,1) for _ in range(2)]
        result=evaluate(rows,"full")
        for method in ("naive","outcome","ipw","aipw"):
            self.assertAlmostEqual(result[method],TRUE_ATE)
        self.assertAlmostEqual(result["policy_regret"],0)
        self.assertTrue(result["aipw_covered"])

    def test_clipping_and_fallback(self):
        rows=[Row((1,1,1),1,10)]*100+[Row((-1,-1,-1),0,9)]
        model=Nuisances(rows,(0,1),(0,1,2))
        self.assertAlmostEqual(model.predict((1,1,1),0.1)[0],0.9)
        self.assertEqual(model.predict((1,1,1),0.1)[3:],(1,1))
        self.assertEqual(model.predict((1,-1,1),0.1)[4],2)

    def test_ess(self):
        self.assertEqual(ess([1,1,1]),3)
        self.assertLess(ess([1,1,100]),3)
        self.assertEqual(ess([0,0]),0)

    def test_grid(self):
        self.assertEqual(len(list(design_configs("weak_overlap"))),6)
        self.assertEqual(len(list(design_configs("randomized"))),4)
        a=run(2,(100,)); b=run(2,(100,))
        self.assertEqual(a,b)
        self.assertEqual(a["independent_simulated_datasets"],8)
        self.assertEqual(a["successful_specification_runs"],36)
        self.assertEqual(len(a["results"]),18)
        self.assertTrue(all(math.isfinite(x["estimates"]["aipw"]["rmse"]) for x in a["results"]))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError): simulate(5,1,"randomized")
        with self.assertRaises(ValueError): evaluate([], "full")
        with self.assertRaises(ValueError): run(1)
        with self.assertRaises(ValueError): evaluate(simulate(100,1,"randomized"),"bad")
        with self.assertRaises(ValueError): evaluate(simulate(100,1,"randomized"),"full",0)

if __name__=="__main__":
    unittest.main()
