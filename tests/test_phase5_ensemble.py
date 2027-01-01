"""Fast unit tests of causality, calibration, uncertainty, and reporting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import unittest
import tempfile
import yaml
from src.ensemble_monitoring.policy import (managed_flags, rank_reference, percentile,
    evidence, apply_policy, calibrate, passes)
from src.ensemble_monitoring.inputs import validate,read_one
from src.ensemble_monitoring.reporting import alarm_episodes,restrict,compare,compose

CORE=["pca","dense","svm"]
ALARM={"clear_samples":3,"critical_votes":3,"critical_samples":2}
CAL={"max_episodes_per_100h":1.0,"max_alert_row_fraction":.01,"min_coverage":.9,
     "vote_persistence_samples":[1,3,5],"fusion_persistence_samples":[3],
     "fusion_quantiles":[.9,.99],"min_training_rows":10}

def grid(n,batch=1,split="validation"):
    return pd.DataFrame({"batch":batch,"tick":np.arange(1,n+1),"time_hr":np.arange(1,n+1)*.2,
                         "split":split,"group":"recipe","fault_batch":int(split=="fault_test"),
                         "fault_active":np.zeros(n,dtype=int)})

def frame(n=100):
    x=grid(n)
    for k in CORE:
        x[f"{k}__eligible"]=True; x[f"{k}__alert"]=False
        x[f"{k}__ratio"]=np.linspace(0,.95,n)
    return x

def refs():
    return {k:np.linspace(0,1,100) for k in CORE}

class TestPhase5(unittest.TestCase):
    def test_rank_reference_training_transform_saturates_not_probability(self):
        ref=rank_reference([3,1,np.nan,2,2],4)
        assert list(ref)==[1,2,2,3]
        got=percentile([0,2,4,np.nan],ref)
        np.testing.assert_allclose(got,[0,.75,1,np.nan],equal_nan=True)
        with self.assertRaises(ValueError):rank_reference([1,1,1],2)

    def test_alarm_persistence_critical_clear(self):
        x=grid(9)
        flags=managed_flags(x,np.ones(9,bool),[1,1,1,1,0,0,0,0,1],
                            [3,3,3,3,0,0,0,0,1],2,ALARM)
        assert flags.severity.tolist()==["advisory","warning","critical","critical","critical","critical","normal","normal","advisory"]
        assert flags.episode_start.sum()==flags.critical_start.sum()==flags.clear.sum()==1
        assert flags.alert.sum()==5

    def test_missing_support_and_gap_reset_without_fabricated_normal(self):
        x=grid(7);x["tick"]=[1,2,3,4,6,7,8]
        flags=managed_flags(x,[1,1,0,1,1,1,1],[1]*7,[3]*7,2,ALARM)
        assert flags.severity.iloc[2]=="unavailable"
        assert flags.alert.tolist()==[False,True,False,False,False,True,True]
        assert flags.episode_start.sum()==2

    def test_batches_never_share_persistence(self):
        x=pd.concat([grid(2,1),grid(2,2)],ignore_index=True)
        flags=managed_flags(x,[1]*4,[1]*4,[3]*4,3,ALARM)
        assert not flags.alert.any()

    def test_prefix_causality(self):
        x=frame(25); x.loc[3:12,"pca__alert"]=True
        x.loc[8:14,"dense__alert"]=True
        spec={"kind":"vote","votes":1,"persistence":2}
        a=apply_policy(x,CORE,refs(),spec,ALARM)
        b=apply_policy(x.iloc[:10],CORE,refs(),spec,ALARM)
        pd.testing.assert_frame_equal(a.iloc[:10],b)

    def test_vote_uses_all_supported_and_fusion_mean(self):
        x=frame(3)
        x.loc[0,"pca__alert"]=True; x.loc[1,"dense__eligible"]=False
        valid,votes,fusion=evidence(x,CORE,refs())
        assert votes.tolist()==[1,0,0]
        assert valid.tolist()==[True,False,True]
        assert np.isnan(fusion[1])
        assert np.isclose(fusion[-1],.95)

    def test_calibration_requires_validation_only_and_no_faults(self):
        x=frame()
        for col,value in [("split","train"),("fault_batch",1),("fault_active",1)]:
            y=x.copy();y.loc[0,col]=value
            with self.assertRaises(ValueError):calibrate(y,CORE,refs(),CAL,ALARM,.2)

    def test_calibration_first_feasible_and_managed_budget(self):
        x=frame(1000)
        x.loc[100:101,"pca__alert"]=True
        selected,grid=calibrate(x,CORE,refs(),CAL,ALARM,.2)
        # Two consecutive frozen votes + 2 clear-lag rows: still within limits.
        assert selected["vote_or"]["persistence"]==1
        choices=grid[grid.selected]
        assert choices.policy.is_unique and choices.passes_budget.all()
        for spec in selected.values():
            assert spec.get("limit",0)<1

    def test_infeasible_without_silent_default(self):
        x=frame(100)
        for k in CORE:
            x[f"{k}__alert"]=True;x[f"{k}__ratio"]=2
        selected,grid=calibrate(x,CORE,refs(),CAL,ALARM,.2)
        assert selected=={}
        assert not grid.selected.any()
        assert not grid.loc[grid.policy.eq("rank_fusion"),"usable_threshold"].any()

    def test_alarm_episode_exposure_and_censor(self):
        x=grid(5)
        flags=managed_flags(x,[1]*5,[0,1,1,0,0],[0,3,3,0,0],1,ALARM)
        ep=alarm_episodes(compose(x,flags),.2)
        assert len(ep)==1 and np.isclose(ep.alert_exposure_hr.iloc[0],.8)
        assert ep.end_reason.iloc[0]=="batch_end" and ep.right_censored.iloc[0]

    def test_common_mask_does_not_create_new_alert_start(self):
        x=grid(4)
        flags=managed_flags(x,[1]*4,[1]*4,[3]*4,1,ALARM)
        s=restrict(compose(x,flags),np.array([False,True,True,True]))
        assert s.alert.sum()==3 and s.episode_start.sum()==0

    def test_selection_event_complementarity_and_exclusion(self):
        normal=grid(1000,1,"normal_test")
        f=grid(10,2,"fault_test");f.loc[[2,3,7,8],"fault_active"]=1
        x=pd.concat([normal,f],ignore_index=True)
        def scores(hits):
            s=x.copy();s["eligible"]=True;s["alert"]=False;s["episode_start"]=False
            s.loc[hits,"alert"]=True;s.loc[hits,"episode_start"]=True
            return s
        candidates={"first":scores([1002]),"second":scores([1007]),"recipe":scores([1002,1007])}
        selection={"exclude":["recipe"],"max_episodes_per_100h":1,"max_alert_row_fraction":.01,"min_coverage":.9}
        val=pd.DataFrame({"candidate":list(candidates),"passes_budget":[True,True,True]})
        own,joint,groups,events,pairs,unique,report=compare(candidates,selection,val,.2)
        assert set(joint.candidate)=={"first","second"}
        assert pairs.either_new.iloc[0]==2 and pairs.both_new.iloc[0]==0
        assert report.research_lead.sum()==1 and report.qualifies.all()

    def test_config_distinct_family(self):
        cfg=yaml.safe_load(Path("config/ensemble_monitoring.yaml").read_text())
        validate(cfg)
        cfg["core"]=["common_dense","raw_dense","native_svm"]
        with self.assertRaises(ValueError):validate(cfg)

    def test_read_one_rejects_changed_metadata_and_optional_score_alignment(self):
        temp=tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        tmp_path=Path(temp.name)
        root=tmp_path/"B"/"demo";root.mkdir(parents=True)
        x=grid(3)
        model={"fit_batches":[],"calibration_batches":[1],"alarm":{"thresholds":{"anomaly_score":.5}}}
        (root/"model.json").write_text(json.dumps(model))
        s=x.assign(anomaly_score=[.1,.2,.3],eligible=True,alert=False,episode_start=False)
        s.to_parquet(root/"scores.parquet",index=False)
        ctx={"active":{"demo":{"phase":4,"name":"demo"}},"paths":{4:tmp_path},
             "splits":pd.DataFrame({"batch":[1],"split_B":["validation"]})}
        read_one(ctx,"B","demo",True,x)
        s.loc[0,"group"]="pat";s.to_parquet(root/"scores.parquet",index=False)
        with self.assertRaisesRegex(ValueError,"key/split mismatch"):read_one(ctx,"B","demo",True,x)
