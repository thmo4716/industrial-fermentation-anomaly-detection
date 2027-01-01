"""Exact-time diagnostic evidence at managed alarm/critical transitions.

PCA T²/SPE and dense reconstruction components are exact additive score
decompositions. SVM center replacement is a local counterfactual, not
additive, causal, SHAP, or a probability. Never modify fitted artifacts.
"""
import numpy as np
import pandas as pd
import joblib, sklearn
from src.monitoring.pipeline import KEYS, score, get_data
from src.ml_monitoring.models import score_detector
from src.ml_monitoring.pipeline import load_detector

def transition_rows(scored, policy):
    rows=[]
    for transition,flag in (("warning_start","episode_start"),("critical_start","critical_start")):
        x=scored.loc[scored[flag],KEYS+["split","group","vote_count","fusion_score","policy_score","severity"]].copy()
        x["transition"]=transition; x["policy"]=policy
        rows.append(x)
    return pd.concat(rows,ignore_index=True)

def explain(ctx,e,frame,models,policies,cfg,development=False):
    cols=KEYS+["split","group","policy","transition"]
    transitions=pd.concat([transition_rows(s,p) for p,s in policies.items()],ignore_index=True) if policies else pd.DataFrame(columns=cols)
    if transitions.empty:
        return (pd.DataFrame(columns=cols+["detector","statistic","score","limit","score_ratio","component_alert"]),
                pd.DataFrame(columns=cols+["detector","statistic","rank","feature","value","interpretation"]),
                pd.DataFrame(columns=cols+["feature","reference_z","rank"]))
    # Each unique time is rescored once, then mapped back to every policy transition.
    indices=transitions[KEYS].drop_duplicates().merge(frame[KEYS].reset_index(names="row"),on=KEYS,validate="one_to_one")
    idx=indices.row.to_numpy()
    at=frame.iloc[idx].reset_index(drop=True)
    parts=[]; evidence=[]; zrows=[]
    frames,ref=get_data(ctx["base"],ctx["meta"],ctx["splits"],e,{"train","validation"} if development else {"normal_test","cross_strategy_test","fault_test"})
    core=cfg["core"]; top=cfg["explainability"]["top_k"]
    # All core models must be supported at managed warning/critical starts.
    for key in core:
        model=models[key]; desc=ctx["active"][key]
        f=at[KEYS].merge(frames[model["block"]],on=KEYS,how="left",validate="one_to_one")
        for stat,limit in model["alarm"]["thresholds"].items():
            evidence.append(at[KEYS].assign(detector=key,statistic=stat,
                score=at[f"{key}__score_{stat}"],limit=limit,score_ratio=at[f"{key}__score_{stat}"]/limit,
                component_alert=at[f"{key}__alert"]))
        if desc["phase"]==3:
            scored, contrib=score(f,ref,model)
            method="exact_additive_score_component" if model["kind"]=="pca" else "rule_channel_not_additive"
        elif model["algorithm"] in {"dense_autoencoder","one_class_svm","isolation_forest"}:
            frozen=ctx["manifests"][4]["versions"]
            for k,v in {"numpy":np.__version__,"scikit-learn":sklearn.__version__,"joblib":joblib.__version__}.items():
                if frozen[k]!=v:
                    raise ValueError(f"Restore the fitted runtime before exact diagnostics ({k})")
            estimator=load_detector(ctx["paths"][4]/e/desc["name"],model)
            scored,contrib=score_detector(f,estimator,model)
            method="exact_additive_score_component"
            if model["algorithm"]=="one_class_svm" and cfg["explainability"]["svm_counterfactual"]:
                changes={}
                for feature,center in zip(model["features"],model["center"]):
                    revised=f.copy(); revised[feature]=center
                    res,_=score_detector(revised,estimator,model)
                    changes[feature]=scored.anomaly_score-res.anomaly_score
                contrib={"anomaly_score":pd.DataFrame(changes)}
                method="score_drop_when_feature_replaced_by_training_center_not_additive"
        else:
            raise ValueError("Exact core explanations support PCA/rules/dense/SVM/IF, not window models")
        for stat in scored:
            if not np.allclose(scored[stat],at[f"{key}__score_{stat}"],rtol=1e-5,atol=1e-8,equal_nan=False):
                raise ValueError(f"Recomputed score differs from frozen score: {e}/{key}/{stat}")
        for stat,table in contrib.items():
            for i,r in table.iterrows():
                ranked=r.dropna().abs().sort_values(ascending=False,kind="stable").index[:top]
                for rank,c in enumerate(ranked,1):
                    parts.append({**at.loc[i,KEYS].to_dict(),"detector":key,"statistic":stat,
                                  "rank":rank,"feature":c,"value":float(r[c]),"interpretation":method,
                                  "full_sum":float(r.sum()) if method=="exact_additive_score_component" else np.nan})
    # Independent physical context: actual value vs golden-batch reference scale.
    raw=at[KEYS].merge(frames["raw"],on=KEYS,validate="one_to_one")
    residual=at[KEYS].merge(frames["residual"],on=KEYS,validate="one_to_one")
    ref=ref.set_index("tick")
    zcols=list(dict.fromkeys(c for key in core for c in models[key]["features"]
                             if c.endswith("__z") and c in residual))
    for i,r in residual[zcols].iterrows():
        for rank,c in enumerate(r.dropna().abs().sort_values(ascending=False,kind="stable").index[:top],1):
            v=c.removesuffix("__z"); tick=int(at.tick.iloc[i])
            zrows.append({**at.loc[i,KEYS].to_dict(),"feature":v,"rank":rank,"reference_z":float(r[c]),
                          "actual":float(raw.loc[i,v]),"reference_median":float(ref.loc[tick,v+"__median"]),
                          "reference_scale":float(ref.loc[tick,v+"__scale"])})
    def attach(rows,extra):
        d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
        if d.empty: return pd.DataFrame(columns=cols+extra)
        return transitions[cols].merge(d,on=KEYS,how="inner",validate="many_to_many")
    return (attach(pd.concat(evidence,ignore_index=True),[]),
            attach(parts,["detector","statistic","rank","feature","value","interpretation"]),
            attach(zrows,["feature","reference_z","rank"]))
