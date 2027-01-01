"""Fast synthetic tests; no real dataset or trained artifact required."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.deployment.inference import canonical,extract_input,completed_batches,online
from src.deployment.validation import verify_independent,attach_truth,batch_fingerprint,cluster_ci,evaluate
from src.deployment.pipeline import atomic_dir,run_folder,verify_hashes
from src.monitoring.pipeline import hash_file

COLS=["x"]
def raw(batch=101,n=20,offset=0.):
    return pd.DataFrame({"batch":batch,"time_hr":np.arange(1,n+1)*.2,"tick":np.arange(1,n+1),"x":np.arange(n,dtype=float)+offset})
def profile():
    return {"online_columns":COLS,"sample_interval_hr":.2,"core":["common_pca","common_dense","native_svm"],
        "config":{"primary":"raw_dense","confirmation":"vote_and","recipe":"recipe","validation":{
        "required_normal_strategies":["recipe","operator","pat"],"minimum_normal_batches":15,"minimum_fault_batches":10,
        "minimum_normal_batches_per_strategy":5,"minimum_coverage":.9,"max_normal_episodes_per_100h":1.,
        "max_normal_alert_row_fraction":.01,"enforce_strategy_budgets":True,"minimum_primary_new_event_fraction":.8,
        "minimum_confirmation_new_event_fraction":.5,"minimum_batch_fault_flag_fraction":.9,
        "maximum_batch_normal_flag_fraction":.2,"bootstrap_replicates":20,"bootstrap_seed":42}}}

class TestDeployment(unittest.TestCase):
    def test_schema_missing_sensor_preserved(self):
        x=raw();x.loc[0,"x"]=np.nan
        y=canonical(x,COLS,.2)
        self.assertTrue(pd.isna(y.x.iloc[0]))
    def test_truth_and_extras_rejected(self):
        with self.assertRaises(ValueError):canonical(raw().assign(fault_active=1),COLS,.2)
    def test_invalid_grid_duplicate_infinite(self):
        for x in [raw().assign(time_hr=lambda f:f.time_hr+.01),pd.concat([raw(),raw()]),raw().assign(x=np.inf)]:
            with self.assertRaises(ValueError):canonical(x,COLS,.2)
    def test_gaps_accepted_online(self):
        x=raw().drop(index=5)
        y=canonical(x,COLS,.2)
        self.assertEqual(len(y),19);self.assertNotIn(6,y.tick.tolist())
    def test_prepare_drops_labels_and_reassigns_single_batch(self):
        feat={"variables":{"x":{"source":"Sensor"}},"metadata":{"batch":"Batch ID","time":"Time (h)",
              "fault_active":"Fault active","fault_batch":"Fault batch"}}
        source=raw(1).rename(columns={"batch":"Batch ID","time_hr":"Time (h)","x":"Sensor"})
        source["Fault active"]=0;source["Fault batch"]=0
        data,truth=extract_input(source,{"profile":profile(),"feature":feat},101)
        self.assertEqual(set(data),{"batch","tick","time_hr","x"})
        self.assertEqual(set(truth.batch),{101})
    def test_online_prefix_and_unavailable_support(self):
        p=profile();p["alarm"]={"clear_samples":3,"critical_samples":3,"critical_votes":3}
        p["confirmation_policy"]={"kind":"vote","votes":3,"persistence":1}
        # Stub only pointwise estimator calculations; run actual reference,
        # detector persistence and managed confirmation on raw telemetry.
        frame=raw(n=10)
        models={}
        for key in ["raw_dense","common_dense","common_pca","native_svm","recipe"]:
            model={"block":"raw" if key in ("raw_dense","recipe") else "residual",
                   "alarm":{"thresholds":{"anomaly_score":.5},"persistence":2}}
            models[key]=model
        tick=np.arange(1,11)
        ref=pd.DataFrame({"tick":tick,"time_hr":tick*.2,"supported":tick<10,
                          "x__median":np.where(tick<10,0.,np.nan),"x__scale":np.where(tick<10,1.,np.nan),
                          "x__q_low":np.where(tick<10,-1.,np.nan),"x__q_high":np.where(tick<10,1.,np.nan)})
        b={"profile":p,"models":models,"estimators":{"raw_dense":None,"common_dense":None,"native_svm":None},
           "refs":{k:np.arange(0,50.) for k in p["core"]},"reference":ref,"reference_columns":["x"]}
        def fake(f,unused,model):
            col="x" if model["block"]=="raw" else "x__z"
            return f[col].abs().rename("anomaly_score").to_frame(),{}
        with patch("src.deployment.inference.score",side_effect=fake),patch("src.deployment.inference.score_detector",side_effect=fake):
            short,_=online(frame.iloc[:5],b,explain=False)
            full,_=online(frame,b,explain=False)
        pd.testing.assert_frame_equal(short,full.iloc[:5].reset_index(drop=True))
        self.assertTrue(full.raw_dense__eligible.iloc[-1])
        self.assertFalse(full.confirmation__eligible.iloc[-1])
        self.assertEqual(full.confirmation__severity.iloc[-1],"unavailable")
    def test_retro_not_complete_or_gapped_never_scores(self):
        bundle={"profile":profile(),"models":{"batch_pca":{}}}
        x,_=completed_batches(raw(),bundle,False)
        self.assertEqual(x.status.iloc[0],"not_complete")
        y,_=completed_batches(raw().drop(index=4),bundle,True)
        self.assertEqual(y.status.iloc[0],"incomplete_telemetry")
        self.assertFalse(y.eligible.iloc[0])
    def test_fingerprints_ignore_batch_id(self):
        self.assertEqual(batch_fingerprint(raw(1),COLS),batch_fingerprint(raw(101),COLS))
    def test_independent_provenance_reuse_and_fresh(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/"online").mkdir()
            raw(1).to_parquet(p/"online/raw.parquet",index=False)
            src=p/"export.csv";raw(101,offset=100).to_csv(src,index=False)
            b={"profile":profile(),"ctx":{"base":p}}
            prov=pd.DataFrame({"batch":[101],"simulation_run_id":["new-a"],"seed":["991"],
                "operating_strategy":["recipe"],"source_export":[str(src)],"independence_attested":[True]})
            with self.assertRaisesRegex(ValueError,"Duplicate historical"):
                verify_independent(raw(101),prov,b)
            with self.assertRaisesRegex(ValueError,"prefix"):
                verify_independent(raw(101,n=10),prov,b)
            with self.assertRaisesRegex(ValueError,"complete time grids"):
                verify_independent(raw(101,offset=100).drop(index=3),prov,b)
            self.assertEqual(verify_independent(raw(101,offset=100),prov,b).source_sha256.iloc[0],hash_file(src))
    def test_truth_exact_join_and_consistency(self):
        data=raw();p=pd.DataFrame({"batch":[101],"operating_strategy":["recipe"]})
        truth=data[["batch","tick"]].assign(fault_batch=1,fault_active=0)
        with self.assertRaises(ValueError):attach_truth(data,truth,p,.2)
        truth.loc[3:5,"fault_active"]=1
        self.assertEqual(attach_truth(data,truth,p,.2).fault_active.sum(),3)
        with self.assertRaises(ValueError):attach_truth(data,truth.iloc[:-1],p,.2)
    def test_cluster_resampling(self):
        lo,hi=cluster_ci([1,2],[10,20],100,42)
        self.assertAlmostEqual(lo,.1);self.assertAlmostEqual(hi,.1)
        self.assertTrue(np.isnan(cluster_ci([1],[10],10,1)[0]))
    def test_independent_reports_and_small_cohort_gate(self):
        a=raw(101,100);b=raw(102,100)
        wide=pd.concat([a,b],ignore_index=True)
        for prefix in ["raw_dense","confirmation","recipe"]:
            wide[prefix+"__eligible"]=True
            wide[prefix+"__alert"]=False
            wide[prefix+"__episode_start"]=False
            wide.loc[104:107,prefix+"__alert"]=True
            wide.loc[104,prefix+"__episode_start"]=True
        truth=wide[["batch","tick"]].assign(fault_batch=lambda x:x.batch.eq(102).astype(int),fault_active=0)
        truth.loc[103:110,"fault_active"]=1
        prov=pd.DataFrame({"batch":[101,102],"operating_strategy":["recipe","recipe"]})
        batch=pd.DataFrame({"batch":[101,102],"eligible":[True,True],"alert":[False,True]})
        reports,summary=evaluate(wide,batch,truth,prov,profile())
        self.assertFalse(summary["cohort_size_pass"])
        self.assertFalse(reports["acceptance_report"].research_gate_pass.any())
        self.assertTrue(reports["acceptance_report"].new_event_fraction.eq(1).all())
        self.assertEqual(len(reports["cluster_bootstrap_ci"]),6)
    def test_atomic_immutability_and_safe_slug(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);dest=p/"example"
            atomic_dir(dest,lambda stage:(stage/"data").write_text("a"))
            with self.assertRaises(FileExistsError):atomic_dir(dest,lambda stage:None)
            verify_hashes(dest,{"data":hash_file(dest/"data")})
            with self.assertRaises(ValueError):verify_hashes(dest,{"data":"wrong"})
            with self.assertRaises(ValueError):run_folder(p,"../escape")

if __name__=="__main__":unittest.main()
