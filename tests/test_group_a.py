import unittest
import pandas as pd
from run_group_a import contamination_plan, contaminated_history, harmonize, COMMON, LEVELS, MUTABLE, paired
from src.simulator import SimulationConfig, simulate_transactions, _baseline_from_warmup
from src.features import build_features, RAW_FEATURES, HYBRID_FEATURES

class GroupATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tx,_,cls.clean=simulate_transactions(SimulationConfig(n_users=20,seed=42))
        cls.plan=contamination_plan(cls.tx,cls.clean,42)

    def test_nested_and_reproducible(self):
        w=self.tx[self.tx.phase.eq("warmup")]
        last=set()
        for level in LEVELS:
            h,a=contaminated_history(self.tx,self.plan,level)
            current=set(a.transaction_id)
            self.assertTrue(last<=current)
            self.assertEqual(len(current),round(len(w)*level/100))
            pd.testing.assert_series_equal(h.transaction_id,w.transaction_id)
            self.assertEqual(set(h.loc[(h[MUTABLE]!=w[MUTABLE]).any(axis=1),"transaction_id"]),current)
            last=current
        self.assertEqual([x[2] for x in self.plan],[x[2] for x in contamination_plan(self.tx,self.clean,42)])

    def test_control_and_raw_invariance(self):
        f,_=build_features(self.tx,self.clean)
        for level in (0,20):
            h,_=contaminated_history(self.tx,self.plan,level)
            profiles={u:_baseline_from_warmup(g.sort_values("timestamp")) for u,g in h.groupby("user_id")}
            ff,_=build_features(self.tx,profiles)
            if level==0: pd.testing.assert_frame_equal(f,ff)
            pd.testing.assert_frame_equal(f.loc[f.phase.ne("warmup"),RAW_FEATURES],ff.loc[ff.phase.ne("warmup"),RAW_FEATURES])
            self.assertEqual(ff.loc[ff.phase.eq("train"),"is_anomaly"].sum(),0)

    def test_harmonization(self):
        h=harmonize(self.tx)
        self.assertEqual(set(h.transaction_id),set(self.tx.transaction_id))
        self.assertEqual(len(RAW_FEATURES+COMMON),10)
        self.assertEqual(len(HYBRID_FEATURES),12)
        self.assertFalse({"device_novelty_user","location_novelty_user"}&set(COMMON))

    def test_pair_alignment(self):
        a=pd.DataFrame({"id":["1","2"],"user":["a","b"],"label":[0,1],"score":[.1,.9]})
        with self.assertRaises(AssertionError): paired(a,a.assign(label=[1,0]),10,42)
