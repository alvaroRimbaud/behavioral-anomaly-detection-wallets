import argparse,json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from run_group_a import CONFIGS,MODELS,SEEDS
p=argparse.ArgumentParser()
p.add_argument("--root",type=Path,required=True)
p.add_argument("--output",type=Path,required=True)
a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True)
tables=[]; contrasts=[]
for f in a.root.rglob("metrics.csv"):
    if not (f.parent/"coverage.json").exists(): continue
    tables.append(pd.read_csv(f))
    try: contrasts.append(pd.read_csv(f.parent/"contrasts.csv"))
    except (pd.errors.EmptyDataError,FileNotFoundError): pass
if not tables: raise SystemExit("No completed artifacts")
df=pd.concat(tables,ignore_index=True)
keys=["experiment","seed","config","model"]
if df.duplicated(keys).any() or df.smoke.nunique()!=1: raise ValueError("Duplicate or mixed scope")
expected={(e,s,c,m) for e,cs in CONFIGS.items() for s in SEEDS for c in cs for m in MODELS}
found=set(map(tuple,df[keys].itertuples(index=False,name=None)))
if not found<=expected: raise ValueError("Unexpected combinations")
df.to_csv(a.output/"all_metrics.csv",index=False)
pd.DataFrame(sorted(expected-found),columns=keys).to_csv(a.output/"missing.csv",index=False)
df.groupby(["experiment","config","model"])[["ap","f1","precision","recall","precision_at_1pct","recall_at_1pct"]].agg(["count","mean","std"]).to_csv(a.output/"aggregate.csv")
if contrasts:
    c=pd.concat(contrasts,ignore_index=True)
    c.to_csv(a.output/"paired_contrasts.csv",index=False)
    c.groupby(["experiment","model","a","b"]).delta_pr_auc.agg(["count","mean","std"]).to_csv(a.output/"contrast_summary.csv")
state=dict(expected=len(expected),completed=len(found),coverage=len(found)/len(expected),smoke=bool(df.smoke.iloc[0]),all_combinations_present=found==expected,scientifically_verified=False,definitive=False)
(a.output/"coverage.json").write_text(json.dumps(state,indent=2))
for e,g in df.groupby("experiment"):
    for metric in ("ap","f1","precision","recall"):
        fig,ax=plt.subplots(figsize=(9,4.5))
        pivot=g.groupby(["config","model"])[metric].mean().unstack().reindex(CONFIGS[e]).dropna(how="all")
        if e=="a2":
            pivot.index=[int(x[1:]) for x in pivot.index]; pivot.plot(ax=ax,marker="o"); ax.set_xlabel("Warm-up contamination (%)")
        else: pivot.plot.bar(ax=ax,rot=20); ax.set_xlabel("Feature configuration")
        ax.set_ylabel(metric.upper()); ax.set_title(e+" — "+metric.upper()+" (available seeds)")
        fig.tight_layout(); fig.savefig(a.output/f"{e}_{metric}.png",dpi=180); plt.close(fig)
print(json.dumps(state,indent=2))
