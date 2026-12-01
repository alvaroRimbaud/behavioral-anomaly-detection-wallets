"""Group A. Independent outputs; no changes to the C1 protocol."""
import argparse
from dataclasses import asdict
from importlib.metadata import version
import hashlib
import json
import os
import platform
import resource
import subprocess
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve
from src.features import RAW_FEATURES, HYBRID_FEATURES, build_features
from src.simulator import SimulationConfig, simulate_transactions, _baseline_from_warmup, _mutate_anomaly, _phase_bounds
from src.models import set_seed, iforest_scores, lof_scores
from src.evaluation import metrics_at_threshold, choose_threshold, precision_at_alert_budgets, paired_bootstrap_pr_auc
from run_demo import _temporal_internal_holdout, _select_if, _select_ae, _select_lof, _jsonable_config
from run_external_validation import load_native, assign_temporal_phases, build_external_features, external_holdout, RAW, INDIVIDUAL
from download_momtsim_original import verify_original

from group_a_protocol import CONFIGS, LEVELS, MODELS, SEEDS

COMMON = list(INDIVIDUAL)
MUTABLE = ["timestamp","amount","recipient_id","device_id","location_zone"]

def write_json(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2,default=str,allow_nan=False))
    tmp.replace(path)

def digest(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()

def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def contamination_plan(tx, clean, seed, max_level=20):
    """Nested effective mutations with independent RNG, no scores."""
    w=tx[tx.phase.eq("warmup")].copy()
    assert not w.is_anomaly.any()
    rng=np.random.default_rng(np.random.SeedSequence([seed,20261130,2]))
    previous=w.sort_values(["user_id","timestamp"]).groupby("user_id").timestamp.shift()
    recipients=np.array([f"R{i:05d}" for i in range(max(5000,tx.user_id.nunique()*5))])
    dims=["amount","hour","frequency","recipient","device","location"]
    bands=[(.18,.33),(.34,.66),(.67,.96)]
    lo,hi=_phase_bounds()["warmup"]
    plan=[]
    needed=round(len(w)*max_level/100)
    for idx in rng.permutation(w.index):
        if len(plan)==needed: break
        row=w.loc[idx]
        for _ in range(20):
            target=float(rng.uniform(*bands[len(plan)%3]))
            chosen=list(rng.choice(dims,size=int(rng.choice([1,2,3],p=[.48,.34,.18])),replace=False))
            prev=previous.loc[idx]
            changed,achieved=_mutate_anomaly(rng,row,clean[row.user_id],recipients,int(row.user_id[1:]),target,chosen,None if pd.isna(prev) else prev)
            mutated_ts = pd.Timestamp(changed.timestamp)
            clipped = not lo <= mutated_ts <= hi
            if clipped:
                offset = pd.Timedelta(minutes=int(rng.integers(1, 60)))
                changed["timestamp"] = lo + offset if mutated_ts < lo else hi - offset
            effective=[c for c in MUTABLE if changed[c]!=row[c]]
            if not effective: continue
            plan.append((idx,{c:changed[c] for c in MUTABLE},dict(transaction_id=row.transaction_id,user_id=row.user_id,anomaly_type="ATO",target_intensity=target,timestamp_boundary_adjusted=clipped,requested_dimensions="|".join(chosen),effective_fields="|".join(effective),generator_intensity_before_clipping=float(np.mean(achieved)) if achieved else target)))
            break
    if len(plan)!=needed: raise RuntimeError("Not enough effective mutations")
    return plan

def contaminated_history(tx,plan,level):
    w=tx[tx.phase.eq("warmup")].copy()
    n=round(len(w)*level/100)
    assert n<=len(plan)
    for idx,values,_ in plan[:n]:
        for c,v in values.items(): w.at[idx,c]=v
    return w,pd.DataFrame([x[2] for x in plan[:n]],columns=["transaction_id","user_id","anomaly_type","target_intensity","timestamp_boundary_adjusted","requested_dimensions","effective_fields","generator_intensity_before_clipping"])

def harmonize(tx):
    d=tx[["transaction_id","user_id","timestamp","phase","amount","recipient_id","is_anomaly"]].copy().reset_index(drop=True)
    d=d.rename(columns={"user_id":"sender","recipient_id":"recipient","is_anomaly":"label"})
    d["step"]=(pd.to_datetime(d.timestamp)-pd.Timestamp("1970-01-01")).dt.total_seconds()//3600
    d["_row_order"]=np.arange(len(d))
    f,_=build_external_features(d,5)
    f["transaction_id"]=d.loc[f.source_index,"transaction_id"].to_numpy()
    assert set(f.transaction_id)==set(tx.transaction_id)
    assert not f.loc[f.phase.eq("train"),"label"].any()
    return f

def evaluate(f,cols,model,seed,tuning,hourly,normal_only):
    label,user,ts=("label","sender","step") if hourly else ("is_anomaly","user_id","timestamp")
    tr,val,te=[f[f.phase.eq(p)].copy() for p in ("train","validation","test")]
    assert tr[ts].max()<val[ts].min() and val[ts].max()<te[ts].min()
    if normal_only: assert not tr[label].any()
    assert val[label].nunique()==2
    assert not set(cols)&{"label","is_anomaly","user_id","sender","transaction_id"}
    fit,es=external_holdout(tr) if hourly else _temporal_internal_holdout(tr,fraction=.20)
    assert fit[ts].max() <= es[ts].min()
    x,xf,xe,xv,xt=[p[cols].to_numpy(float) for p in (tr,fit,es,val,te)]
    yv=val[label].to_numpy(int)
    if model=="IF":
        best,search=_select_if(x,xv,yv,seed,tuning)
        vs,cfg=best[3],best[2]
        score_test = lambda: iforest_scores(best[1], xt)
    elif model=="AE":
        best,search=_select_ae(xf,xe,xv,yv,seed,tuning)
        vs,cfg=best[3],best[2]
        score_test = lambda: best[1].score_samples(xt)
    else:
        best,search=_select_lof(x,xv,yv,tuning)
        vs,cfg=best[4],best[3]
        score_test = lambda: lof_scores(best[1], best[2], xt)
    threshold,vf1=choose_threshold(yv,vs)
    started = time.perf_counter()
    scores = score_test()
    inference_seconds = time.perf_counter() - started
    y=te[label].to_numpy(int)
    assert np.unique(y).size == 2
    m=metrics_at_threshold(y,scores,threshold)
    budgets=precision_at_alert_budgets(y,scores)
    one=budgets[budgets.alert_budget.eq(.01)].iloc[0]
    m.update(ap=m["pr_auc"],validation_f1=float(vf1),selected_config=_jsonable_config(cfg),
             features=cols,n_train=len(tr),n_validation=len(val),n_test=len(te),n_anomalies=int(y.sum()),
             prevalence=float(y.mean()),fit_seconds=float(best[-1]),inference_seconds=inference_seconds,
             validation_ap=float(best[0]),n_candidates=len(search),precision_at_1pct=float(one.precision_at_k),recall_at_1pct=float(one.recall_at_k))
    if model=="AE":
        m.update(ae_best_epoch=int(best[1].best_epoch), ae_early_stop_loss=float(best[1].best_early_stop_loss),
                 n_train_fit=len(fit), n_train_early_stop=len(es))
    ident=te.transaction_id if "transaction_id" in te else te.source_index
    pred=pd.DataFrame(dict(id=ident.to_numpy(),user=te[user].to_numpy(),label=y,score=scores))
    pr,re,_=precision_recall_curve(y,scores)
    return m,pred,budgets,search,pd.DataFrame(dict(precision=pr,recall=re))

def phase_audit(frame, user, clock, label):
    audit = {}
    for phase, part in frame.groupby("phase", sort=False):
        audit[phase] = {"users": int(part[user].nunique()), "rows": len(part),
                        "positives": int(part[label].sum()), "prevalence": float(part[label].mean()),
                        "first": str(part[clock].min()), "last": str(part[clock].max())}
    return audit


def paired(a,b,n,seed):
    a=a.sort_values("id").reset_index(drop=True)
    b=b.sort_values("id").reset_index(drop=True)
    pd.testing.assert_frame_equal(a[["id","user","label"]],b[["id","user","label"]])
    return paired_bootstrap_pr_auc(a.label.to_numpy(),a.score.to_numpy(),b.score.to_numpy(),a.user.to_numpy(),n_bootstrap=n,seed=seed)

def main():
    start_job = time.perf_counter()
    p=argparse.ArgumentParser()
    p.add_argument("--experiment",choices=CONFIGS,required=True)
    p.add_argument("--seed",type=int,choices=SEEDS,required=True)
    p.add_argument("--models",nargs="+",choices=MODELS,default=list(MODELS))
    p.add_argument("--configs",nargs="+")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--data",type=Path)
    p.add_argument("--provenance",type=Path)
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    configs=a.configs or list(CONFIGS[a.experiment])
    if len(set(configs))!=len(configs) or not set(configs)<=set(CONFIGS[a.experiment]) or len(set(a.models))!=len(a.models): p.error("Invalid or duplicate selections")
    out=a.output; out.mkdir(parents=True,exist_ok=True)
    users,tuning,n=(50,"off",20) if a.smoke else (500,"full",1000)
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    meta=dict(experiment=a.experiment,seed=a.seed,commit=commit,tuning=tuning,bootstrap=n,smoke=a.smoke,python=platform.python_version(),run_id=os.getenv("GITHUB_RUN_ID"),run_attempt=os.getenv("GITHUB_RUN_ATTEMPT"))
    meta["dependencies"] = {name: version(name) for name in (
        "numpy", "pandas", "scikit-learn", "scipy", "torch", "matplotlib"
    )}
    meta["system"] = platform.platform()
    set_seed(a.seed)
    frames={}
    if a.experiment=="a1-external":
        if not a.data or not a.provenance: p.error("Original CSV and provenance required")
        prov=json.loads(a.provenance.read_text())
        if prov.get("version") not in (2,"2") or prov.get("filename")!=a.data.name or not prov.get("publisher_catalog_file"): raise ValueError("Publisher v2 catalog record required")
        checked=verify_original(a.data,prov["publisher_catalog_file"])
        d,sha=load_native(a.data,"momtsim",0,.05)
        assert sha==checked["sha256"]==prov["sha256"]
        d = assign_temporal_phases(d)
        f,coverage=build_external_features(d,5)
        coverage["phases"] = phase_audit(f, "sender", "step", "label")
        coverage["phases_pre_eligibility"] = phase_audit(d, "sender", "step", "label")
        frames={"external_raw":(f,RAW,True),"external_hybrid":(f,RAW+COMMON,True)}
        meta.update(data_sha256=sha,source=checked,coverage=coverage,training_policy="label-blind possibly contaminated",sender_fraction=.05)
    else:
        sim = SimulationConfig(n_users=users,seed=a.seed)
        tx,_,clean=simulate_transactions(sim)
        f,_=build_features(tx,clean)
        meta.update(data_sha256=digest(tx),users=users,n_transactions=len(tx),training_policy="normal-only",
                    simulator=asdict(sim), phases=phase_audit(tx,"user_id","timestamp","is_anomaly"))
        if a.experiment=="a1-internal":
            frames={"raw":(f,RAW_FEATURES,False),"reduced":(f,RAW_FEATURES+COMMON,False),"full":(f,HYBRID_FEATURES,False)}
            if any(c.startswith("harmonized") for c in configs):
                h=harmonize(tx)
                frames.update(harmonized_raw=(h,RAW,True),harmonized_hybrid=(h,RAW+COMMON,True))
        else:
            plan=contamination_plan(tx,clean,a.seed,max(int(c[1:]) for c in configs))
            post=f[f.phase.ne("warmup")].sort_values("transaction_id").reset_index(drop=True)
            for c in configs:
                level=int(c[1:])
                w,audit=contaminated_history(tx,plan,level)
                profiles={u:_baseline_from_warmup(g.sort_values("timestamp")) for u,g in w.groupby("user_id")}
                # Only profile estimation changes, not the original observed raw stream.
                ff = f if level == 0 else build_features(tx,profiles)[0]
                after=ff[ff.phase.ne("warmup")].sort_values("transaction_id").reset_index(drop=True)
                keep=["transaction_id","user_id","is_anomaly"]+RAW_FEATURES
                pd.testing.assert_frame_equal(post[keep],after[keep])
                if level == 0 and profiles != clean:
                    raise RuntimeError("B0 profiles differ from C1 construction")
                frames[c]=(ff,HYBRID_FEATURES,False)
                audit.to_csv(out/f"{c}_mutations.csv",index=False)
                pd.DataFrame([dict(user=u,amount_median=b["amount_median"],amount_mad=b["amount_mad"],gap_median=b["gap_median_hours"],daily_median=b["daily_count_median"],recipient_distinct=len(b["recipient_counts"]),device_distinct=len(b["device_counts"]),location_distinct=len(b["location_counts"])) for u,b in profiles.items()]).to_csv(out/f"{c}_profiles.csv",index=False)
                write_json(out/f"{c}_contamination.json",dict(target_pct=level,effective_pct=len(audit)/len(w)*100,n_changed=len(audit),n_warmup=len(w),n_affected_users=int(audit.user_id.nunique()),warmup_sha256=digest(w),scope="profile only"))
    write_json(out/"protocol.json",meta)
    metrics=[]; scores={}
    for c in configs:
        f,cols,hourly=frames[c]
        matrix_sha = digest(f)
        normal_only = a.experiment != "a1-external"
        for model in a.models:
            folder=out/c/model; folder.mkdir(parents=True,exist_ok=True)
            fp=hashlib.sha256(json.dumps([commit,a.experiment,a.seed,c,model,cols,tuning,n,meta["data_sha256"],matrix_sha,meta["dependencies"],meta["python"]]).encode()).hexdigest()
            done=folder/"complete.json"
            names=["scores.csv","budgets.csv","search.csv","pr.csv"]
            if a.resume and done.exists():
                s=json.loads(done.read_text())
                if s["fingerprint"]!=fp or any(not (folder/z).exists() or file_hash(folder/z)!=s["hashes"][z] for z in names): raise RuntimeError(f"Incompatible checkpoint: {folder}")
                m=s["metric"]
            else:
                set_seed(a.seed); start=time.perf_counter()
                m,pred,budget,search,pr=evaluate(f,cols,model,a.seed,tuning,hourly,normal_only)
                m.update(experiment=a.experiment,seed=a.seed,config=c,model=model,elapsed_seconds=time.perf_counter()-start,smoke=a.smoke,
                         dataset_sha256=meta["data_sha256"],features_sha256=matrix_sha,commit=commit,
                         run_id=meta["run_id"],run_attempt=meta["run_attempt"],tuning=tuning)
                for name,table in zip(names,[pred,budget,search,pr]): table.to_csv(folder/name,index=False)
                write_json(done,dict(fingerprint=fp,metric=m,hashes={z:file_hash(folder/z) for z in names}))
            metrics.append(m)
            scores[c,model]=pd.read_csv(folder/"scores.csv",dtype={"id":str,"user":str})
    pairs={"a1-internal":[("reduced","raw"),("full","reduced"),("full","raw"),("harmonized_hybrid","harmonized_raw")],"a1-external":[("external_hybrid","external_raw")],"a2":[(c,"b0") for c in CONFIGS["a2"] if c!="b0"]}[a.experiment]
    rows=[]
    for model in a.models:
        for i,(x,y) in enumerate(pairs):
            if (x,model) not in scores or (y,model) not in scores: continue
            row=paired(scores[x,model],scores[y,model],n,a.seed*100+i)
            row.update(experiment=a.experiment,seed=a.seed,model=model,a=x,b=y)
            rows.append(row)
    pd.DataFrame(metrics).to_csv(out/"metrics.csv",index=False)
    pd.DataFrame(rows).to_csv(out/"contrasts.csv",index=False)
    write_json(out/"coverage.json",dict(requested=[[c,m] for c in configs for m in a.models],completed=[[m["config"],m["model"]] for m in metrics],full_scope=not a.smoke and set(configs)==set(CONFIGS[a.experiment]) and set(a.models)==set(MODELS)))
    write_json(out/"resources.json", {"wall_seconds": time.perf_counter() - start_job,
                                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
    print(pd.DataFrame(metrics)[["experiment","seed","config","model","ap","f1"]].to_string(index=False))

if __name__=="__main__": main()
