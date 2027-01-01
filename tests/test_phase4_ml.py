"""Run from repository root: python -m unittest discover -s tests -p "test_phase4*.py" -v"""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits

from src.ml_monitoring.models import balanced_indices, causal_windows, fit_detector, score_detector
from src.ml_monitoring.pipeline import fit, evaluate
from src.ml_monitoring.reporting import paired_reports
from src.monitoring.alerts import alarm_flags, calibrate

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT/"config/ml_monitoring.yaml").read_text())


def quick_config():
    c = copy.deepcopy(CFG)
    c["threads"] = 1
    c["isolation_forest"].update(n_estimators=12, max_train_rows=400)
    c["one_class_svm"].update(max_train_rows=300)
    c["dense_autoencoder"].update(epochs=3, max_train_rows=400, batch_size=64)
    c["lstm_autoencoder"].update(epochs=1, max_train_rows=100, batch_size=16, window_samples=3)
    c["lstm_autoencoder"]["enabled"] = False
    return c


def samples():
    rng = np.random.default_rng(22)
    d = pd.DataFrame(rng.normal(0, .5, size=(120, 3)), columns=["x","y","z"])
    d["batch"] = np.repeat([1,2,3],40)
    d["tick"] = np.tile(np.arange(1,41),3)
    d["time_hr"] = d.tick*.2
    d["split"] = "train"
    d["fault_batch"] = 0
    return d


class TestMachineLearning(unittest.TestCase):
    def test_balanced_sampling_deterministic(self):
        b = np.repeat([1,2,3],[2,20,30])
        a = balanced_indices(b,12,10)
        self.assertEqual(len(np.unique(a)),12)
        self.assertEqual(list(np.bincount(b[a])[1:]),[2,5,5])
        np.testing.assert_array_equal(a,balanced_indices(b,12,10))
        with self.assertRaises(ValueError):
            balanced_indices(b,2,10)

    def test_causal_windows_gaps_batch_boundary_missing_and_prefix(self):
        x = np.arange(12,dtype=float).reshape(-1,1)
        b = np.array([1]*7+[2]*5)
        t = np.array([1,2,3,4,6,7,8,1,2,3,4,5])
        x[2] = np.nan
        w, ends = causal_windows(x,b,t,3)
        self.assertEqual(ends.tolist(),[6,9,10,11])
        for window,end in zip(w,ends):
            np.testing.assert_array_equal(window[:,0],x[end-2:end+1,0])
        p, q = causal_windows(x[:10],b[:10],t[:10],3)
        np.testing.assert_array_equal(p,w[ends<10])
        np.testing.assert_array_equal(q,ends[ends<10])

    def test_no_validation_or_label_inputs(self):
        train = samples()
        for alg in ["isolation_forest","one_class_svm","dense_autoencoder"]:
            with self.assertRaisesRegex(ValueError,"normal train"):
                fit_detector(train.assign(split="validation"),["x","y","z"],alg,quick_config())
            with self.assertRaisesRegex(ValueError,"whitelist"):
                fit_detector(train,["x","batch"],alg,quick_config())
        with self.assertRaisesRegex(ValueError,"normal train"):
            fit_detector(train.assign(fault_batch=1),["x","y","z"],"isolation_forest",quick_config())

    def test_detector_scores_higher_for_outlier_and_frozen_scaler(self):
        c = quick_config()
        train = samples()
        normal = train.iloc[:5].copy()
        normal[["x","y","z"]] = 0.
        test = pd.concat([normal,normal.assign(x=30,y=30,z=30)],ignore_index=True)
        test.loc[9,"x"] = np.nan
        for algorithm in ["isolation_forest","one_class_svm","dense_autoencoder"]:
            est, model = fit_detector(train,["x","y","z"],algorithm,c)
            np.testing.assert_allclose(model["center"],train[["x","y","z"]].mean())
            s, contrib = score_detector(test,est,model)
            self.assertTrue(s.iloc[9].isna().all())
            self.assertGreater(s.anomaly_score.iloc[5:9].mean(),s.anomaly_score.iloc[:5].mean())
            self.assertGreaterEqual(s.anomaly_score.min(),0.)
            if algorithm=="dense_autoencoder":
                np.testing.assert_allclose(s.anomaly_score,contrib["anomaly_score"].sum(axis=1,min_count=3),equal_nan=True)
            np.testing.assert_allclose(score_detector(test.iloc[:5],est,model)[0],s.iloc[:5])

    def test_calibration_and_persistence(self):
        k = pd.DataFrame({"batch":[1]*8+[2]*8,"tick":list(range(1,9))*2})
        s = pd.DataFrame({"anomaly_score":[0,2,2,2,0,np.nan,2,2,2,2,2,0,0,0,0,0]})
        f = alarm_flags(k,s,{"anomaly_score":1},3)
        self.assertEqual(np.flatnonzero(f.episode_start).tolist(),[3,10])
        c = quick_config()["calibration"]
        a,g = calibrate(k,s,c,.2)
        self.assertTrue(g.loc[g.selected,"passes_budget"].iloc[0])
        self.assertEqual(a["persistence"],3)

    def test_pairing_joint_support_preserves_alarm_state(self):
        b = pd.DataFrame({"batch":[91]*5,"tick":range(1,6),"time_hr":np.arange(1,6)*.2,
            "split":"fault_test","group":"fault","fault_batch":1,"fault_active":[0,1,1,1,0],
            "eligible":[True]*5,"alert":[False,True,True,True,False],"episode_start":[False,True,False,False,False]})
        a = b.copy()
        a.loc[1,["eligible","alert","episode_start"]] = False
        groups,events = paired_reports(a,b,.2,False,True)
        self.assertEqual([r["eligible_rows"] for r in groups],[4,4])
        self.assertEqual(groups[1]["episodes"],0)
        self.assertEqual(events[1]["detected_events"],1)
        self.assertEqual(events[1]["new_episode_events"],0)
        with self.assertRaisesRegex(ValueError,"key mismatch"):
            paired_reports(a.iloc[:-1],b,.2,False,True)

    @unittest.skipUnless(importlib.util.find_spec("tensorflow"),"Optional TensorFlow not installed")
    def test_optional_lstm_smoke(self):
        c=quick_config()
        t=samples()
        est,model=fit_detector(t,["x","y","z"],"lstm_autoencoder",c)
        score,contrib=score_detector(t,est,model)
        self.assertTrue(score.iloc[:2].isna().all().all())
        self.assertTrue(score.iloc[40:42].isna().all().all())
        np.testing.assert_allclose(score.anomaly_score,contrib["anomaly_score"].sum(axis=1,min_count=3),equal_nan=True,rtol=1e-6)
        with tempfile.TemporaryDirectory() as tmp:
            from src.ml_monitoring.pipeline import save_detector,load_detector
            d=Path(tmp)/"model"
            save_detector(d,est,model)
            np.testing.assert_allclose(score_detector(t,load_detector(d,model),model)[0],score,rtol=1e-5,equal_nan=True)

    def test_end_to_end_frozen_phase2_phase3_phase4(self):
        from src.features.build_features import build
        from src.features.preprocessing import validate_frame
        from src.monitoring.pipeline import fit as fit3, evaluate as evaluate3, hash_file
        fcfg=yaml.safe_load((ROOT/"config/feature_config.yaml").read_text())
        splits=yaml.safe_load((ROOT/"config/split_config.yaml").read_text())
        pcfg=yaml.safe_load((ROOT/"config/monitoring_config.yaml").read_text())
        rng=np.random.default_rng(23)
        rows=[]
        for group,spec in splits["groups"].items():
            for b in spec["ids"]:
                for tick in range(1,23+b%4):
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
                    rows.append(row)
        frame=pd.DataFrame(rows);fcfg["expected_rows"]=len(frame)
        frame=validate_frame(frame,fcfg)
        c=quick_config()
        with tempfile.TemporaryDirectory() as tmp, threadpool_limits(limits=1):
            p=Path(tmp); base=p/"phase2"; p3=p/"phase3"; p4=p/"phase4"
            build(frame,fcfg,splits,base)
            p3.mkdir(); fit3(base,p3,pcfg)
            (p3/"evaluation").mkdir(); evaluate3(base,p3,p3/"evaluation",pcfg,True)
            h=hash_file(p3/"evaluation/test_summary.csv")
            p4.mkdir(); fit(base,p3,p4,c)
            manifest=json.loads((p4/"manifest.json").read_text())
            self.assertEqual(len(manifest["model_hashes"]),44)
            self.assertFalse((p4/"evaluation").exists())
            d=pd.read_csv(p4/"development_summary.csv")
            self.assertEqual(len(d),22)
            self.assertTrue(d.validation_passes_budget.all())
            self.assertEqual(set(pd.read_parquet(p4/"A/one_class_svm__raw/scores.parquet").split),{"train","validation"})
            ev=p4/"evaluation";ev.mkdir()
            evaluate(base,p3,p4,ev,c,True)
            self.assertEqual(len(pd.read_csv(ev/"benchmark_summary.csv")),34)
            self.assertEqual(hash_file(p3/"evaluation/test_summary.csv"),h)
            self.assertEqual(set(pd.read_parquet(ev/"B/dense_autoencoder__residual/scores.parquet").split),{"normal_test","fault_test"})
            self.assertTrue((ev/"paired_pca_event_metrics.csv").exists())
            self.assertTrue((ev/"matched_common_metrics.csv").exists())
            target=p4/"A/one_class_svm__raw/model.json"
            target.write_text(target.read_text()+" ")
            with self.assertRaisesRegex(ValueError,"Frozen model changed"):
                evaluate(base,p3,p4,p/"bad",c,True)


if __name__ == "__main__":
    unittest.main()
