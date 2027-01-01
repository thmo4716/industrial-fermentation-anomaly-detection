"""Run with streamlit run app/fermentation_monitor.py from the repository root.
Read-only dashboard for saved causal predictions; no estimator deserialization.
"""
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Fermentation Monitor",page_icon="🧪",layout="wide")
BASE=Path(__file__).resolve().parents[1]/"data/models/phase6"
COLORS={"normal":"#13795b","advisory":"#b7791f","warning":"#d97706","critical":"#b91c1c","unavailable":"#64748b"}
def load_json(p):return json.loads(p.read_text(encoding="utf-8"))
def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as stream:
        for block in iter(lambda:stream.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def verify(folder,hashes):
    for rel,expected in hashes.items():
        p=folder/rel
        if not p.is_file() or digest(p)!=expected:raise ValueError(f"Changed or missing run artifact: {rel}")
def clip(df,batch,tick):
    return df.loc[df.batch.eq(batch)&df.tick.le(tick)].copy()
def figure():
    fig,ax=plt.subplots(figsize=(10,3.5))
    ax.set_facecolor("#f8fafc");fig.patch.set_facecolor("white")
    ax.grid(axis="y",color="#e2e8f0");ax.spines[["right","top"]].set_visible(False)
    return fig,ax
def render(fig):
    fig.tight_layout();st.pyplot(fig,use_container_width=True);plt.close(fig)

st.title("Industrial fermentation monitor")
st.caption("IndPenSim · Experiment B · Research monitoring only — not validated plant control or batch release")
if not (BASE/"profile.json").is_file():
    st.info("Register the Phase 6 profile and create a replay or inference run in your scoring environment.")
    st.stop()
profile=load_json(BASE/"profile.json")
runs=sorted(p for p in (BASE/"runs").glob("*") if (p/"manifest.json").is_file())
if not runs:
    st.info("No prediction runs. Execute the Phase 6 replay command first.")
    st.stop()
folder=st.sidebar.selectbox("Prediction run",runs,format_func=lambda p:p.name)
manifest=load_json(folder/"manifest.json")
try:
    if manifest["profile_sha256"]!=digest(BASE/"profile.json"):raise ValueError("Profile mismatch")
    verify(folder,manifest["output_hashes"])
except (ValueError,OSError) as e:
    st.error(str(e));st.stop()
mode=manifest["mode"]
label={"reviewed_replay":"Previously reviewed historical benchmark","independent_prediction":"New predictions — truth not used in inference","unverified_inference":"Unverified inference — not independent validation"}.get(mode,mode)
st.info(label)
wide=pd.read_parquet(folder/"online_scores.parquet")
raw=pd.read_parquet(folder/"telemetry.parquet")
ref=pd.read_parquet(folder/"reference_profile.parquet")
batch=int(st.sidebar.selectbox("Batch",sorted(wide.batch.unique())))
q=wide.loc[wide.batch.eq(batch)].sort_values("tick").reset_index(drop=True)
tag=f"cursor_{folder.name}_{batch}"
if tag not in st.session_state:st.session_state[tag]=0
step=int(st.sidebar.selectbox("Advance observations",[1,5,10,25,50],index=1))
def move(delta):
    st.session_state[tag]=int(np.clip(st.session_state[tag]+delta,0,len(q)-1))
buttons=st.sidebar.columns(3)
buttons[0].button("Reset",on_click=lambda:move(-len(q)),use_container_width=True)
buttons[1].button("◀ Back",on_click=move,args=(-step,),use_container_width=True)
buttons[2].button("Next ▶",on_click=move,args=(step,),use_container_width=True)
if len(q)>1:
    cursor=st.sidebar.slider("Replay position",0,len(q)-1,key=tag,format="%d")
else:cursor=0
current=q.iloc[cursor];tick=int(current.tick);prefix=q.iloc[:cursor+1]
st.sidebar.caption(f"{cursor+1} of {len(q)} observations revealed")
st.sidebar.progress((cursor+1)/len(q))
is_end=cursor==len(q)-1
status=("alert" if current.raw_dense__alert else "normal") if current.raw_dense__eligible else "unavailable"
conf=str(current.confirmation__severity)
recipe=("alert" if current.recipe__alert else "normal") if current.recipe__eligible else "unavailable"
a,b,c,d=st.columns(4)
a.metric("Batch elapsed time",f"{current.time_hr:.1f} h")
b.metric("Raw dense AE",status.upper())
c.metric("AND confirmation",conf.upper())
d.metric("Core votes",f"{int(current.confirmation__vote_count)}/3" if pd.notna(current.confirmation__vote_count) else "Unavailable")
st.caption(f"Recipe conformance: {recipe}. Confirmation is independent; it does not suppress the primary alarm.")
monitor,diagnose,history,retro,validation=st.tabs(["Process monitoring","Diagnostics","Alarm history","End-of-batch assessment","Independent validation"])
with monitor:
    st.subheader("Anomaly evidence")
    fig,ax=figure()
    ax.plot(prefix.time_hr,prefix.raw_dense__ratio,label="Primary raw dense AE / limit",color="#2563eb")
    ax.axhline(1,color="#64748b",ls="--",label="Frozen threshold")
    ax.scatter(prefix.loc[prefix.raw_dense__alert,"time_hr"],prefix.loc[prefix.raw_dense__alert,"raw_dense__ratio"],s=13,color="#dc2626",label="Primary alert")
    ax.set(xlabel="Elapsed time (h)",ylabel="Score / frozen threshold");ax.legend(loc="best",fontsize=8);render(fig)
    fig,ax=figure()
    for key,color in [("common_pca","#64748b"),("common_dense","#0d9488"),("native_svm","#9333ea")]:
        ax.plot(prefix.time_hr,prefix[f"{key}__ratio"],label=key,color=color,lw=1.4)
    ax.axhline(1,color="#64748b",ls="--",lw=.8)
    ax.set(xlabel="Elapsed time (h)",ylabel="Core detector ratio");ax.legend(loc="best",fontsize=8);render(fig)
    st.subheader("Process trajectory vs. golden batch")
    available=[c for c in profile["online_columns"] if c+"__median" in ref]
    variable=st.selectbox("Process variable",available,index=available.index("dissolved_oxygen") if "dissolved_oxygen" in available else 0)
    sensor=clip(raw,batch,tick).merge(ref[["tick",variable+"__median",variable+"__q_low",variable+"__q_high"]],on="tick",how="left",validate="many_to_one")
    fig,ax=figure()
    ax.plot(sensor.time_hr,sensor[variable],color="#2563eb",label="Observed")
    ax.plot(sensor.time_hr,sensor[variable+"__median"],color="#0d9488",label="Frozen reference median")
    ax.fill_between(sensor.time_hr,sensor[variable+"__q_low"],sensor[variable+"__q_high"],alpha=.17,color="#0d9488",label="Reference 5–95% envelope")
    ax.set(xlabel="Elapsed time (h)",ylabel=variable);ax.legend(loc="best",fontsize=8);render(fig)
    if "reviewed_truth.csv" in manifest["output_hashes"]:
        if st.checkbox("Reveal historical simulator fault labels up to replay position"):
            truth=clip(pd.read_csv(folder/"reviewed_truth.csv"),batch,tick)
            st.dataframe(truth.loc[truth.fault_active.eq(1),["time_hr","fault_active"]],hide_index=True,use_container_width=True)
with diagnose:
    st.subheader("Transition explanations")
    contributions=clip(pd.read_csv(folder/"feature_contributions.csv"),batch,tick)
    reference=clip(pd.read_csv(folder/"reference_diagnostics.csv"),batch,tick)
    if contributions.empty and reference.empty:
        st.info("No explained transitions at this replay position.")
    else:
        transitions=pd.concat([contributions[["channel","transition","tick","time_hr"]],
                               reference[["channel","transition","tick","time_hr"]]],ignore_index=True).drop_duplicates()
        transitions=transitions.sort_values(["tick","channel","transition"],ascending=[False,True,True]).reset_index(drop=True)
        idx=st.selectbox("Alarm transition",range(len(transitions)),format_func=lambda i:
            f"{transitions.time_hr.iloc[i]:.1f} h · {transitions.channel.iloc[i]} · {transitions.transition.iloc[i]}")
        at=transitions.iloc[idx]
        def select(df):
            return df.loc[df.tick.eq(at.tick)&df.channel.eq(at.channel)&df.transition.eq(at.transition)]
        components=select(contributions)
        if len(components):
            for (detector,stat),g in components.groupby(["detector","statistic"]):
                fig,ax=figure();g=g.sort_values("rank",ascending=False)
                ax.barh(g.feature,g.value,color=np.where(g.value>=0,"#0d9488","#dc2626"))
                ax.set(title=f"{detector} · {stat}",xlabel="Method-specific contribution");render(fig)
            st.dataframe(components[["detector","statistic","rank","feature","value","interpretation"]],hide_index=True,use_container_width=True)
        z=select(reference)
        if len(z):
            st.subheader("Golden batch deviations")
            st.dataframe(z[["feature","actual","reference_median","reference_scale","reference_z"]],hide_index=True,use_container_width=True)
        st.caption("PCA/dense components are additive within a statistic. SVM local replacements and reference deviations are diagnostic evidence, not causal proof.")
with history:
    st.subheader("Observed alarm transitions")
    alarm=prefix.loc[prefix.raw_dense__episode_start|prefix.confirmation__episode_start|prefix.confirmation__critical_start|
                     prefix.confirmation__clear|prefix.confirmation__reset|prefix.recipe__episode_start,
        ["time_hr","raw_dense__episode_start","confirmation__episode_start","confirmation__critical_start",
         "confirmation__clear","confirmation__reset","confirmation__severity","recipe__episode_start"]]
    st.dataframe(alarm,hide_index=True,use_container_width=True)
    st.caption("History is restricted to the revealed time. Unsupported rows are unavailable, not normal.")
with retro:
    st.subheader("Retrospective batch PCA")
    if not is_end:st.info("Assessment remains hidden until the replay reaches the last observation.")
    else:
        b=pd.read_csv(folder/"retrospective.csv");b=b.loc[b.batch.eq(batch)]
        st.dataframe(b,hide_index=True,use_container_width=True)
        p=pd.read_csv(folder/"retrospective_contributions.csv");p=p.loc[p.batch.eq(batch)]
        if len(p):st.dataframe(p,hide_index=True,use_container_width=True)
        if not manifest["complete"]:st.info("No completed-batch decision was requested for this run.")
with validation:
    st.subheader("Independent labelled cohort")
    valid=folder/"validation"
    if not (valid/"manifest.json").is_file():st.info("No independent validation report for this prediction run.")
    elif st.checkbox("Open completed-cohort research report (not part of online replay)"):
        report=load_json(valid/"manifest.json")
        try:
            if report["prediction_manifest_sha256"]!=digest(folder/"manifest.json"):raise ValueError("Prediction link mismatch")
            verify(valid,report["output_hashes"])
        except (ValueError,OSError) as e:st.error(str(e))
        else:
            st.json(load_json(valid/"acceptance_summary.json"))
            st.dataframe(pd.read_csv(valid/"acceptance_report.csv"),hide_index=True,use_container_width=True)
            st.dataframe(pd.read_csv(valid/"cluster_bootstrap_ci.csv"),hide_index=True,use_container_width=True)
