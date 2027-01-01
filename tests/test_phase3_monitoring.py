"""Run with python -m unittest discover -s tests -p "test_phase3*.py" -v."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.monitoring.pca import fit_pca,score_pca
from src.monitoring.rules import fit_rule,score_rule
from src.monitoring.alerts import alarm_flags,calibrate
from src.monitoring.evaluation import event_summary
from src.monitoring.pipeline import fit,evaluate,derive_specs,verify_inputs

ROOT=Path(__file__).resolve().parents[1]
CFG=yaml.safe_load((ROOT/"config/monitoring_config.yaml").read_text())

class TestMonitoring(unittest.TestCase):
    def test_pca_formulas_and_contributions(self):
        rng=np.random.default_rng(42)
        f=pd.DataFrame(rng.normal(size=(100,4)),columns=list("abcd"))
        model=fit_pca(f,list(f),CFG["pca"],2)
        s,c=score_pca(f,model)
        x=(f[model["features"]].to_numpy()-model["mean"])/model["std"]
        p=np.array(model["loadings"]);lam=np.array(model["eigenvalues"])
        np.testing.assert_allclose(s.t2,((x@p)**2/lam).sum(axis=1),rtol=1e-10)
        np.testing.assert_allclose(s.spe,((x-x@p@p.T)**2).sum(axis=1),rtol=1e-10)
        for col in s:np.testing.assert_allclose(s[col],c[col].sum(axis=1),atol=1e-10)
        bad=f.copy();bad.iloc[0,0]=np.nan
        ss,cc=score_pca(bad,model);self.assertTrue(ss.iloc[0].isna().all())
        self.assertTrue(cc["spe"].iloc[0].isna().all())

    def test_rank_and_constant(self):
        f=pd.DataFrame({"x":range(10),"y":np.arange(10)*2,"z":1})
        m=fit_pca(f,list(f),CFG["pca"],10)
        self.assertEqual(m["rank"],1);self.assertEqual(m["n_components"],1)
        self.assertEqual(m["dropped_training_constant"],["z"])
        self.assertTrue(np.isfinite(score_pca(f,m)[0]).all().all())

    def test_persistence_no_backdating_or_cross_batch(self):
        k=pd.DataFrame({"batch":[1]*8+[2]*4,"tick":[1,2,3,4,5,7,8,9,1,2,3,4]})
        s=pd.DataFrame({"score":[2,2,2,np.nan,2,2,2,2,2,2,0,2]})
        flags=alarm_flags(k,s,{"score":1},3)
        self.assertEqual(list(np.flatnonzero(flags.alert)),[2,7])
        self.assertEqual(list(np.flatnonzero(flags.episode_start)),[2,7])
        self.assertFalse(flags.eligible.iloc[3])
        prefix=alarm_flags(k.iloc[:5],s.iloc[:5],{"score":1},3)
        pd.testing.assert_frame_equal(prefix,flags.iloc[:5])

    def test_joint_or_calibration_budget(self):
        k=pd.DataFrame({"batch":np.repeat([1,2],50),"tick":np.tile(np.arange(1,51),2)})
        s=pd.DataFrame({"t2":np.arange(100)%17,"spe":np.arange(100)[::-1]%19})
        c=copy.deepcopy(CFG["calibration"]);c["persistence_samples"]=1;c["max_episodes_per_100h"]=0
        alarm,grid=calibrate(k,s,c,.2)
        self.assertTrue(grid.loc[grid.selected,"passes_budget"].iloc[0])
        self.assertIn(alarm["quantile"], c["online_quantiles"])
        self.assertFalse(alarm_flags(k,s,alarm["thresholds"]).alert.any())
        flags=alarm_flags(k.iloc[:1],pd.DataFrame({"t2":[0],"spe":[2]}),{"t2":1,"spe":1})
        self.assertTrue(flags.alert.iloc[0])

    def test_reference_score_and_recipe_tolerance(self):
        ref=pd.DataFrame({"tick":[1,2],"supported":[True,False],"time_hr":[.2,.4],
            "x__median":[10,np.nan],"x__scale":[.1,np.nan],
            "x__q_low":[9,np.nan],"x__q_high":[11,np.nan]})
        train=pd.DataFrame({"batch":[1],"tick":[1],"time_hr":[.2],"x":[10.]})
        test=pd.DataFrame({"batch":[2,2],"tick":[1,2],"time_hr":[.2,.4],"x":[12.,20.]})
        rule=fit_rule(train,ref,["x"],"univariate")
        s,_=score_rule(test,ref,rule)
        self.assertAlmostEqual(s.iloc[0,0],10)
        self.assertTrue(pd.isna(s.iloc[1,0]))
        recipe=fit_rule(train,ref,["x"],"recipe",{"x":1.})
        r,_=score_rule(test,ref,recipe)
        self.assertAlmostEqual(r.iloc[0,0],2.)
        self.assertTrue(pd.isna(r.iloc[1,0]))

    def test_event_latency_already_active_and_coverage(self):
        f=pd.DataFrame({"batch":[91]*9,"tick":range(1,10),"time_hr":np.arange(1,10)*.2,
            "split":"fault_test","fault_active":[0,1,1,0,1,1,0,1,1],
            "eligible":[1,1,1,1,1,1,1,0,0],"alert":[1,1,0,0,0,1,0,0,0],
            "episode_start":[1,0,0,0,0,1,0,0,0]})
        e=event_summary(f,.2)
        self.assertEqual(len(e),3)
        self.assertTrue(e.iloc[0].already_active_at_start)
        self.assertEqual(e.iloc[0].latency_hr,0.)
        self.assertAlmostEqual(e.iloc[1].latency_hr,.2)
        self.assertFalse(e.iloc[2].scorable)

    def test_batch_pca_calibration(self):
        k=pd.DataFrame({"batch":[1,2,3,4,5]})
        s=pd.DataFrame({"t2":[1,2,3,4,5],"spe":[5,4,3,2,1]})
        a,g=calibrate(k,s,CFG["calibration"],.2,True)
        f=alarm_flags(k,s,a["thresholds"],1,True)
        self.assertLessEqual(f.alert.mean(),CFG["calibration"]["max_alert_batch_fraction"])

    def test_end_to_end_with_phase2_modules(self):
        # Requires the existing Phase 2 extension. Sensor values are synthetic.
        from src.features.build_features import build
        from src.features.preprocessing import validate_frame
        fcfg=yaml.safe_load((ROOT/"config/feature_config.yaml").read_text())
        scfg=yaml.safe_load((ROOT/"config/split_config.yaml").read_text())
        rng=np.random.default_rng(4)
        records=[]
        for group,spec in scfg["groups"].items():
            for b in spec["ids"]:
                for tick in range(1,32+b%4):
                    row={"batch":b,"time_hr":tick*.2,"fault_active":int(group=="fault" and 8<=tick<=12),
                         "fault_batch":spec["fault_batch"],"control":spec["control"],"pat":spec["pat"],"batch_reference":b}
                    for i,(name,v) in enumerate(fcfg["variables"].items()):
                        value=30+i+tick*.2+rng.normal(0,.5)
                        if name in {"aeration","water_injection","head_pressure","broth_dump","oil_feed"} or (name in {"sugar_feed","paa_feed"} and group in {"recipe","fault"}):
                            value=30+i+tick*.2
                        if v["group"]=="offline" and tick%5:value=np.nan
                        if v["group"]=="constant":value=100 if name=="agitator" else 0
                        if row["fault_active"] and name=="ph":value+=5
                        row[name]=value
                    records.append(row)
        frame=pd.DataFrame(records);fcfg["expected_rows"]=len(frame)
        frame=validate_frame(frame,fcfg)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);base=p/"phase2";out=p/"phase3"
            build(frame,fcfg,scfg,base)
            out.mkdir()
            m,meta,split,dt=verify_inputs(base,CFG)
            specs=derive_specs(base,m,CFG)
            self.assertEqual(len(specs["A"]["recipe"]["features"]),7)
            self.assertEqual(len(specs["B"]["recipe"]["features"]),5)
            self.assertEqual(len(specs["A"]["common_residual_pca"]["features"]),13)
            self.assertEqual(len(specs["B"]["residual_pca"]["features"]),15)
            fit(base,out,CFG)
            frozen=json.loads((out/"manifest.json").read_text())
            self.assertEqual(len(frozen["model_hashes"]),12)
            dev=pd.read_parquet(out/"A/raw_pca/scores.parquet")
            self.assertEqual(set(dev.split),{"train","validation"})
            ev=out/"evaluation";ev.mkdir()
            evaluate(base,out,ev,CFG,True)
            test=pd.read_parquet(ev/"A/raw_pca/scores.parquet")
            self.assertTrue(set(test.split).isdisjoint({"train","validation"}))
            self.assertEqual(len(pd.read_csv(ev/"A/raw_pca/provisional_fault_events.csv")),10)
            matched=pd.read_csv(ev/"matched_common_metrics.csv")
            self.assertEqual(set(matched.experiment),{"A","B"})
            self.assertEqual(matched.groupby("experiment").mutually_heldout_batches.sum().to_dict(),{"A":25,"B":25})
            self.assertTrue((matched.groupby("group").eligible_rows.nunique()==1).all())
            # Frozen models are immutable, even if someone edits JSON.
            path=out/"A/raw_pca/model.json";path.write_text(path.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"Frozen model changed"):
                evaluate(base,out,p/"re_eval",CFG,True)

if __name__=="__main__":unittest.main()
