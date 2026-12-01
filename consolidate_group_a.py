"""Validate and combine completed Group A checkpoints, including partial runs."""
import argparse
from itertools import product
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from group_a_protocol import CONFIGS, MODELS, SEEDS
from run_group_a import file_hash, paired, write_json

KEYS = ["experiment", "seed", "config", "model"]
METRICS = ["ap", "f1", "precision", "recall", "precision_at_1pct", "recall_at_1pct",
           "fp", "fn", "threshold", "prevalence"]
PAIRS = {
    "a1-internal": [("reduced", "raw"), ("full", "reduced"), ("full", "raw"),
                    ("harmonized_hybrid", "harmonized_raw")],
    "a1-external": [("external_hybrid", "external_raw")],
    "a2": [(config, "b0") for config in CONFIGS["a2"] if config != "b0"],
}
C1_MODELS = {"Isolation Forest": "IF", "Autoencoder": "AE", "LOF baseline": "LOF"}


def read_checkpoints(root, smoke, expected_commit):
    rows = {}
    paths = {}
    expected_files = {"scores.csv", "budgets.csv", "search.csv", "pr.csv"}
    provenance = {}
    for path in sorted(root.rglob("complete.json")):
        data = json.loads(path.read_text())
        m = data["metric"]
        if m["smoke"] != smoke or m["commit"] != expected_commit:
            raise ValueError(f"Unexpected profile or commit: {path}")
        key = tuple(m[k] for k in KEYS)
        protocol_path = path.parents[2] / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        if (
            set(data["hashes"]) != expected_files
            or any(file_hash(path.with_name(name)) != value for name, value in data["hashes"].items())
            or any(m[k] != protocol[k] for k in ("experiment", "seed", "commit", "tuning", "smoke"))
            or m["dataset_sha256"] != protocol["data_sha256"]
        ):
            raise ValueError(f"Checkpoint integrity failed: {path}")
        if key in rows:
            previous = json.loads(paths[key].read_text())
            stable_files = expected_files - {"search.csv"}
            if (previous["fingerprint"] != data["fingerprint"]
                    or any(previous["hashes"][name] != data["hashes"][name] for name in stable_files)):
                raise ValueError(f"Conflicting duplicate result: {key}")
            continue
        predictions = pd.read_csv(path.with_name("scores.csv"), dtype={"id": str, "user": str})
        expected_candidates = {"IF": 18, "AE": 12, "LOF": 3}[m["model"]] if not smoke else 1
        search = pd.read_csv(path.with_name("search.csv"))
        if (
            predictions.id.duplicated().any()
            or len(predictions) != m["n_test"]
            or predictions.label.sum() != m["n_anomalies"]
            or len(search) != expected_candidates
            or m["n_candidates"] != expected_candidates
            or not np.isclose(average_precision_score(predictions.label, predictions.score), m["ap"])
        ):
            raise ValueError(f"Unexpected predictions or search details: {path}")
        rows[key] = m
        paths[key] = path
        provenance[protocol_path] = protocol
    return rows, paths, provenance


def build_contrasts(rows, paths, smoke):
    contrasts = []
    for experiment, seed, model in product(CONFIGS, SEEDS, MODELS):
        for i, (a, b) in enumerate(PAIRS[experiment]):
            ka, kb = (experiment, seed, a, model), (experiment, seed, b, model)
            if ka not in rows or kb not in rows:
                continue
            ma, mb = rows[ka], rows[kb]
            if ma["dataset_sha256"] != mb["dataset_sha256"]:
                raise ValueError(f"Mismatched source data for {ka} and {kb}")
            dfs = [pd.read_csv(paths[key].with_name("scores.csv"), dtype={"id": str, "user": str})
                   for key in (ka, kb)]
            result = paired(*dfs, 20 if smoke else 1000, seed * 100 + i)
            result.update(experiment=experiment, seed=seed, model=model, a=a, b=b)
            for name in METRICS:
                baseline = mb[name]
                result[f"delta_{name}"] = ma[name] - baseline
                result[f"relative_{name}_pct"] = (ma[name] / baseline - 1) * 100 if baseline else np.nan
            contrasts.append(result)
    return pd.DataFrame(contrasts)


def compare_c1(metrics, directory):
    source = json.loads((directory / "source.json").read_text())
    for name in ("metrics_all_seeds.csv", "precision_at_k_all_seeds.csv"):
        if source["sha256"][name] != file_hash(directory / name):
            raise ValueError(f"C1 reference checksum mismatch: {name}")
    c1 = pd.read_csv(directory / "metrics_all_seeds.csv")
    top = pd.read_csv(directory / "precision_at_k_all_seeds.csv")
    top = top[top.alert_budget.eq(.01)].rename(columns={"precision_at_k": "precision_at_1pct",
                                                          "recall_at_k": "recall_at_1pct"})
    keys = ["seed", "feature_set", "model"]
    c1 = c1.merge(top[keys + ["precision_at_1pct", "recall_at_1pct"]], on=keys, validate="one_to_one")
    c1 = c1.rename(columns={"pr_auc": "ap"})
    c1.model = c1.model.map(C1_MODELS)
    columns = ["ap", "f1", "precision", "recall", "threshold", "fp", "fn", "precision_at_1pct", "recall_at_1pct"]
    out = []
    for _, row in metrics.iterrows():
        if (row.experiment, row.config) not in {("a1-internal", "raw"), ("a1-internal", "full"), ("a2", "b0")}:
            continue
        feature = "raw" if row.config == "raw" else "raw+individualizadas"
        ref = c1[(c1.seed == row.seed) & (c1.model == row.model) & (c1.feature_set == feature)].iloc[0]
        same_tx = row.dataset_sha256 == source["sha256"][f"seed_{row.seed}/transactions_demo.csv"]
        same_config = json.loads(row.selected_config) == json.loads(ref.selected_config)
        same_values = all(np.isclose(row[name], ref[name], rtol=1e-6, atol=1e-8) for name in columns)
        out.append({**{k: row[k] for k in KEYS}, "same_transactions_hash": same_tx,
                    "same_selected_config": same_config, "match": same_tx and same_config and same_values,
                    **{f"c1_{name}": ref[name] for name in columns},
                    **{f"delta_{name}": row[name] - ref[name] for name in columns}})
    return pd.DataFrame(out)


def write_fig(fig, target):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(target.with_suffix(f".{extension}"), dpi=220)
    plt.close(fig)


def plot_results(df, contrasts, paths, out, complete):
    suffix = "" if complete else " · cobertura parcial"
    for exp, group in df.groupby("experiment"):
        for metric in ("ap", "f1", "precision", "recall"):
            fig, ax = plt.subplots(figsize=(9, 4.8))
            grouped = group.groupby(["config", "model"])[metric]
            pivot = grouped.mean().unstack().reindex(CONFIGS[exp]).dropna(how="all")
            if exp == "a2":
                pivot.index = [int(x[1:]) for x in pivot.index]
                pivot.plot(ax=ax, marker="o")
                ax.set_xlabel("Contaminación del warm-up (%)")
            else:
                pivot.plot.bar(ax=ax, rot=20)
                ax.set_xlabel("Representación")
            ax.set_ylabel("AP" if metric == "ap" else metric.capitalize())
            ax.set_title(f"{exp.upper()} · {metric.upper()} por modelo{suffix}")
            ax.grid(axis="y", alpha=.25)
            write_fig(fig, out / f"{exp}_{metric}")
    for scope in ("a1-internal", "a1-external"):
        for model in MODELS:
            subset = df[(df.experiment == scope) & (df.model == model)]
            if subset.empty:
                continue
            seeds = sorted(subset.seed.unique())
            fig, axes = plt.subplots(1, len(seeds), figsize=(3.2 * len(seeds), 3.6), squeeze=False)
            for ax, seed in zip(axes[0], seeds):
                for row in subset[subset.seed == seed].itertuples():
                    k = (scope, seed, row.config, model)
                    curve = pd.read_csv(paths[k].with_name("pr.csv"))
                    ax.step(curve.recall, curve.precision, where="post", label=row.config, lw=1)
                prevalence = subset.loc[subset.seed == seed, "prevalence"].iloc[0]
                ax.axhline(prevalence, ls=":", color="0.4", label="Prevalencia")
                ax.set(title=f"Semilla {seed}", xlabel="Recall", xlim=(0, 1), ylim=(0, 1))
                ax.legend(fontsize=6)
            axes[0][0].set_ylabel("Precision")
            fig.suptitle(f"{scope.upper()} · curvas Precision–Recall · {model}{suffix}")
            write_fig(fig, out / f"{scope}_pr_{model}")
    if contrasts.empty:
        return
    for exp, group in contrasts.groupby("experiment"):
        for col in (("delta_ap", "delta_f1", "relative_ap_pct") if exp == "a2" else ("delta_ap",)):
            data = group.assign(contrast=group.a + " − " + group.b)
            pivot = data.groupby(["contrast", "model"], sort=False)[col].mean().unstack()
            fig, ax = plt.subplots(figsize=(9, 4.8))
            if exp == "a2":
                pivot.index = [int(s.split()[0][1:]) for s in pivot.index]
                pivot.sort_index().plot(ax=ax, marker="o")
                ax.set_xlabel("Contaminación del warm-up (%)")
            else:
                pivot.plot.bar(ax=ax, rot=20)
                ax.set_xlabel("Representaciones comparadas")
            ax.axhline(0, color="0.4", lw=.8)
            ax.set_ylabel({"delta_ap": "ΔAP", "delta_f1": "ΔF1", "relative_ap_pct": "Variación de AP (%)"}[col])
            ax.set_title(f"{exp.upper()} · cambio medio frente a referencia{suffix}")
            write_fig(fig, out / f"{exp}_{col}")


def compare_datasets(contrasts, df, out, complete):
    pairings = [
        ("Nativo", "reduced", "raw"),
        ("Armonizado", "harmonized_hybrid", "harmonized_raw"),
    ]
    external = contrasts[contrasts.experiment.eq("a1-external")]
    pieces = []
    for design, a, b in pairings:
        internal = contrasts[(contrasts.experiment == "a1-internal") & (contrasts.a == a) & (contrasts.b == b)]
        for label, frame in (("T12", internal), ("MoMTSim", external)):
            for row in frame.itertuples():
                prev = df[(df.experiment == row.experiment) & (df.seed == row.seed)
                          & (df.config == row.b) & (df.model == row.model)].prevalence.iloc[0]
                pieces.append(dict(design=design, dataset=label, model=row.model, seed=row.seed,
                                   prevalence=prev, delta_ap=row.delta_ap,
                                   relative_ap_pct=row.relative_ap_pct))
    if not pieces:
        return
    relative = pd.DataFrame(pieces)
    relative.to_csv(out / "a1_mejora_relativa.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, (design, group) in zip(axes, relative.groupby("design")):
        group.groupby(["model", "dataset"]).relative_ap_pct.mean().unstack().plot.bar(ax=ax, rot=0)
        ax.set(title=design, xlabel="Detector")
        ax.axhline(0, color="0.4", lw=.8)
    axes[0].set_ylabel("Mejora relativa de AP (%)")
    fig.suptitle("A1 · mejora dentro de cada dataset" + ("" if complete else " · cobertura parcial"))
    write_fig(fig, out / "a1_mejora_relativa")


def profile_outputs(paths, out, complete):
    summaries = []
    per_user = []
    seen = set()
    for (experiment, seed, config, model), path in sorted(paths.items()):
        if experiment != "a2" or (seed, config) in seen:
            continue
        seen.add((seed, config))
        folder = path.parents[2]
        audit = json.loads((folder / f"{config}_contamination.json").read_text())
        profiles = pd.read_csv(folder / f"{config}_profiles.csv")
        mutations = pd.read_csv(folder / f"{config}_mutations.csv")
        counts = mutations.groupby("user_id").size()
        if mutations.transaction_id.duplicated().any() or len(mutations) != audit["n_changed"]:
            raise ValueError(f"Invalid contamination evidence: {seed}/{config}")
        summaries.append(dict(seed=seed, config=config, **audit))
        profiles["contaminated"] = profiles.user.map(counts).fillna(0).astype(int)
        per_user.append(profiles.assign(seed=seed, level=int(config[1:])))
    if not summaries:
        return
    pd.DataFrame(summaries).to_csv(out / "a2_contaminacion.csv", index=False)
    profiles = pd.concat(per_user)
    profiles.to_csv(out / "a2_perfiles_por_usuario.csv", index=False)
    cols = ["amount_median", "amount_mad", "gap_median", "daily_median",
            "recipient_distinct", "device_distinct", "location_distinct"]
    b0 = profiles[profiles.level.eq(0)].set_index(["seed", "user"])[cols]
    if b0.empty:
        return
    changes = profiles.join(b0, on=["seed", "user"], rsuffix="_b0")
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for ax, (col, label) in zip(axes.flat, [("amount_median", "Mediana de monto"),
        ("amount_mad", "MAD de monto"), ("gap_median", "Mediana de intervalo (h)"),
        ("device_distinct", "Dispositivos distintos")]):
        changes["delta"] = (changes[col] - changes[f"{col}_b0"]).abs()
        changes.groupby("level").delta.mean().plot(ax=ax, marker="o")
        ax.set(xlabel="Contaminación (%)", ylabel="Cambio absoluto medio", title=label)
    fig.suptitle("A2 · cambios en los perfiles" + ("" if complete else " · cobertura parcial"))
    write_fig(fig, out / "a2_perfiles")


def consolidate(root, output, profile, commit, c1_dir):
    output.mkdir(parents=True, exist_ok=True)
    smoke = profile == "smoke"
    rows, paths, provenance = read_checkpoints(root, smoke, commit)
    expected = {(e, s, c, m) for e, cs in CONFIGS.items() for s, c, m in product(SEEDS, cs, MODELS)}
    found = set(rows)
    if not found <= expected:
        raise ValueError(f"Unexpected combinations: {found - expected}")
    complete = found == expected and not smoke
    missing = pd.DataFrame(sorted(expected - found), columns=KEYS)
    missing.to_csv(output / "missing.csv", index=False)
    state = dict(expected=len(expected), completed=len(found), coverage=len(found)/len(expected),
                 smoke=smoke, all_combinations_present=complete, commit=commit, by_experiment={})
    for exp in CONFIGS:
        n = sum(key[0] == exp for key in found)
        total = sum(key[0] == exp for key in expected)
        state["by_experiment"][exp] = {"completed": n, "expected": total, "coverage": n / total}
    state["github_run_ids"] = sorted({r["run_id"] for r in rows.values() if r["run_id"]})
    write_json(output / "coverage.json", state)
    if not rows:
        return state
    df = pd.DataFrame([rows[k] for k in sorted(rows)])
    df.to_csv(output / "all_metrics.csv", index=False)
    write_json(output / "all_metrics.json", [rows[k] for k in sorted(rows)])
    resources = []
    for path, protocol in provenance.items():
        time_path = path.with_name("resources.json")
        if time_path.exists():
            resources.append({**{k: protocol[k] for k in ("experiment", "seed", "run_id", "run_attempt")},
                              **json.loads(time_path.read_text())})
    pd.DataFrame(resources).to_csv(output / "resources.csv", index=False)
    write_json(output / "protocols.json", list(provenance.values()))
    df.groupby(["experiment", "config", "model"])[METRICS].agg(["count", "mean", "std"]).to_csv(output / "aggregate.csv")
    contrasts = build_contrasts(rows, paths, smoke)
    contrasts.to_csv(output / "paired_contrasts.csv", index=False)
    if not contrasts.empty:
        contrast_metrics = [c for c in contrasts if c.startswith(("delta_", "relative_"))]
        contrasts.groupby(["experiment", "model", "a", "b"])[contrast_metrics].agg(["count", "mean", "std"]).to_csv(output / "contrast_summary.csv")
        compare_datasets(contrasts, df, output, complete)
    if not smoke:
        reference = compare_c1(df, c1_dir)
        reference.to_csv(output / "c1_comparison.csv", index=False)
        state["c1_rows_compared"] = len(reference)
        state["c1_rows_matching"] = int(reference["match"].sum()) if len(reference) else 0
    state["paired_contrasts_completed"] = len(contrasts)
    state["paired_contrasts_expected"] = sum(map(len, PAIRS.values())) * len(SEEDS) * len(MODELS)
    write_json(output / "coverage.json", state)
    plot_results(df, contrasts, paths, output, complete)
    profile_outputs(paths, output, complete)
    score_rows = []
    for key, path in paths.items():
        if key[0] != "a2":
            continue
        scores = pd.read_csv(path.with_name("scores.csv"))
        for label, group in scores.groupby("label"):
            q05, q50, q95 = group.score.quantile([.05, .50, .95])
            score_rows.append({**dict(zip(KEYS, key)), "label": int(label),
                               "p05": q05, "p50": q50, "p95": q95,
                               "threshold": rows[key]["threshold"], "n": len(group)})
    pd.DataFrame(score_rows).to_csv(output / "a2_score_quantiles.csv", index=False)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=("smoke", "full"), required=True)
    parser.add_argument("--c1", type=Path, default=Path("evidence/group_a_c1_reference"))
    args = parser.parse_args()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    state = consolidate(args.root, args.output, args.profile, commit, args.c1)
    print(json.dumps(state, indent=2))
    if state["completed"] == 0:
        raise SystemExit("No complete checkpoint")


if __name__ == "__main__":
    main()
