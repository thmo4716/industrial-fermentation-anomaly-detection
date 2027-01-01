"""Standalone unittest suite; also discoverable by pytest."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.features.preprocessing import (load_yaml, validate_frame, fit_scaler,
                                        transform_scaler, candidate_columns, read_phase1, KEYS)
from src.data.split_batches import make_splits
from src.features.golden_batch import fit_reference
from src.features.residual_features import apply_reference
from src.features.temporal_features import build_temporal
from src.features.domain_features import build_domain
from src.features.build_features import build

ROOT=Path(__file__).resolve().parents[1]
CFG=load_yaml(ROOT/"config/feature_config.yaml")
SPLITS=load_yaml(ROOT/"config/split_config.yaml")

def fixture():
    """Synthetic sensor values, genuine schema/split pattern, shorter batches."""
    rng=np.random.default_rng(42)
    records=[]
    for group,spec in SPLITS["groups"].items():
        for b in spec["ids"]:
            n=45 if b==100 else 25+(b%4)
            for tick in range(1,n+1):
                row={"batch":b,"time_hr":tick*.2,"fault_active":int(group=="fault" and 8<=tick<=12),
                     "fault_batch":spec["fault_batch"],"control":spec["control"],"pat":spec["pat"],"batch_reference":b}
                for i,(c,v) in enumerate(CFG["variables"].items()):
                    row[c]=(np.nan if v["group"]=="offline" and tick%5 else 20+i+tick*.1+rng.normal(0,.2))
                row["agitator"]=100.;row["ammonia_shots"]=0.
                records.append(row)
    df=pd.DataFrame(records)
    cfg=copy.deepcopy(CFG)
    cfg["expected_rows"]=len(df)
    return validate_frame(df,cfg),cfg

class TestPhase2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df,cls.cfg=fixture()

    def test_split_integrity(self):
        s=make_splits(self.df,SPLITS)
        self.assertEqual(s.split_A.value_counts().to_dict(),{"cross_strategy_test":60,"train":20,"fault_test":10,"validation":5,"normal_test":5})
        self.assertEqual(s.split_B.value_counts().to_dict(),{"train":60,"validation":15,"normal_test":15,"fault_test":10})
        self.assertTrue((s.loc[s.fault_batch.eq(1),["split_A","split_B"]]=="fault_test").all().all())
        bad=copy.deepcopy(SPLITS);bad["experiments"]["A"]["train"].append(91)
        with self.assertRaises(ValueError):make_splits(self.df,bad)

    def test_schema_guards(self):
        x=self.df.copy();x.loc[1,"time_hr"]=x.loc[0,"time_hr"]
        with self.assertRaises(ValueError):validate_frame(x,self.cfg)
        x=self.df.copy();x.loc[0,"ph"]=np.nan
        with self.assertRaises(ValueError):validate_frame(x,self.cfg)

    def test_reference_train_only_and_unsupported_tail(self):
        cols=["ph"];ids=SPLITS["experiments"]["A"]["train"]
        ref=fit_reference(self.df,cols,ids,CFG["reference"])
        modified=self.df.copy();modified.loc[~modified.batch.isin(ids),"ph"]+=10000
        pd.testing.assert_frame_equal(ref,fit_reference(modified,cols,ids,CFG["reference"]))
        res=apply_reference(self.df,ref,cols)
        self.assertTrue(res.loc[res.tick.eq(45),"ph__z"].isna().all())
        self.assertTrue(np.isfinite(res.loc[res.tick.eq(1),"ph__z"]).all())

    def test_temporal_prefix_invariance(self):
        cols=["ph"];cfg=CFG["temporal"]
        full=build_temporal(self.df,cols,cfg,.2)
        prefix=self.df.loc[self.df.tick<=10]
        short=build_temporal(prefix,cols,cfg,.2)
        pd.testing.assert_frame_equal(full.loc[full.tick<=10].reset_index(drop=True),short)
        self.assertTrue(full.loc[full.tick.eq(1),"ph__lag_1"].isna().all())
        self.assertTrue(full.loc[full.tick.lt(5),"ph__mean_5"].isna().all())
        row=full.loc[(full.batch==1)&(full.tick==5)].iloc[0]
        self.assertAlmostEqual(row["ph__mean_5"],self.df.loc[(self.df.batch==1)&(self.df.tick<=5),"ph"].mean())

    def test_domain_prefix_and_batch_reset(self):
        full=build_domain(self.df,.2,CFG["domain"])
        short=build_domain(self.df.loc[self.df.tick<=3],.2,CFG["domain"])
        pd.testing.assert_frame_equal(full.loc[full.tick<=3].reset_index(drop=True),short)
        first=self.df.loc[self.df.tick==1,"sugar_feed"].to_numpy()*.2
        np.testing.assert_allclose(full.loc[full.tick==1,"sugar_feed__cumulative_nominal_l"],first)
        self.assertNotIn("rq_provisional",full)

    def test_scaling_fit_only_and_constant(self):
        frame=self.df[KEYS+["ph","agitator"]]
        ids=list(range(1,21));sc=fit_scaler(frame,ids,["ph","agitator"])
        self.assertIn("agitator",sc["dropped"])
        changed=frame.copy();changed.loc[~changed.batch.isin(ids),"ph"]+=999
        self.assertEqual(sc,fit_scaler(changed,ids,["ph","agitator"]))
        z=transform_scaler(frame,sc)
        self.assertEqual(list(z),["ph"])
        self.assertAlmostEqual(z.loc[frame.batch.isin(ids),"ph"].mean(),0.)
        self.assertAlmostEqual(z.loc[frame.batch.isin(ids),"ph"].std(ddof=0),1.)

    def test_end_to_end_parquet(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            source=root/"processed";source.mkdir()
            rename={k:v["source"] for k,v in CFG["variables"].items()}
            rename.update({("time_hr" if k=="time" else k):v for k,v in CFG["metadata"].items()})
            original=self.df.drop(columns="tick").rename(columns=rename)
            for i,indices in enumerate(np.array_split(np.arange(len(original)),3)):
                part = original.iloc[indices]
                part.to_parquet(source/f"part-{i:05}.parquet",index=False)
            frame=read_phase1({"data":{"processed_dir":"processed"}},self.cfg,root)
            manifest=build(frame,self.cfg,SPLITS,root/"out")
            self.assertEqual(manifest["batches"],100)
            raw=pd.read_parquet(root/"out/online/raw.parquet")
            self.assertEqual(len(raw.columns),23)
            for label in ["fault_active","fault_batch","control","pat","penicillin"]:
                self.assertNotIn(label,raw)
            for e in ["A","B"]:
                b=pd.read_parquet(root/f"out/{e}/batch_features.parquet")
                self.assertEqual(len(b),100)
                self.assertNotIn("penicillin__last_observed",b)
                s=json.loads((root/f"out/{e}/scalers.json").read_text())
                for block in s.values():
                    self.assertTrue(set(block["fit_batches"]).isdisjoint(range(91,101)))
                    self.assertFalse(set(block["parameters"]) & {"batch","time_hr","tick","fault_active","fault_batch"})

if __name__=="__main__":
    unittest.main()
