import argparse
import json
from collections import Counter
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ATTACK_COL, EXPERIMENTS, REPORTS, SEED, TARGET
from src.data import load_split
from src.explain import StageBundle, format_value, output_label, top_k

METRICS = ["lime_r2", "lime_abs_gap", "shap_abs_error", "top3_agreement", "direction_agreement"]


def summarize(df):
    return df[METRICS].agg(["mean", "median", "std", "min", "max", "count"]).T


def pick_cases(df):
    cases = {}
    strong = df[df.top3_agreement >= 2 / 3]
    if len(strong):
        cases["1_high_fidelity_strong_agreement"] = strong.loc[strong.lime_r2.idxmax()]
    cases["2_low_fidelity"] = df.loc[df.lime_r2.idxmin()]
    dis = df.sort_values(["top3_agreement", "direction_agreement", "lime_r2"], na_position="first")
    if len(dis) > 1:
        dis = dis[dis.order != cases["2_low_fidelity"].order]
    cases["3_disagreement"] = dis.iloc[0]
    return cases


def case_figure(r, title, path):
    feats, xlabel = r["features"], f"Contribution to {output_label(r)}"
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, vals, labels, name in [
        (axes[0], r["lime"]["weights"], [r["lime"]["rules"].get(i, f) for i, f in enumerate(feats)], "LIME"),
        (axes[1], r["shap"]["values"], [f"{f} = {format_value(r['raw_values'][f])}" for f in feats], "SHAP")]:
        idx = top_k(vals, 8)[::-1]
        ax.barh([labels[i] for i in idx], np.asarray(vals)[idx],
                color=["#c0392b" if vals[i] > 0 else "#2471a3" for i in idx])
        ax.axvline(0, color="grey", lw=0.8); ax.set_title(name); ax.set_xlabel(xlabel)
        ax.tick_params(axis="y", labelsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["binary", "attack_type"], required=True)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--sample-seed", type=int, default=SEED)
    ap.add_argument("--lime-seed", type=int, default=SEED)
    ap.add_argument("--stability-seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    ap.add_argument("--stability-num-samples", type=int, default=None)
    ap.add_argument("--stability-row", type=int, default=None, help="position within the sample")
    args = ap.parse_args()

    out = EXPERIMENTS / "explanations" / args.stage; out.mkdir(parents=True, exist_ok=True)
    fig_dir = REPORTS / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    test = load_split("test")

    if args.stage == "binary":
        b, pool = StageBundle("binary"), test
    else:
        # Stage 2 is evaluated where it is actually used: test rows that stage 1 flags as attacks
        s1, b = StageBundle("binary"), StageBundle("attack_type")
        pool = test[s1.proba(s1.encode(test))[:, 1] >= s1.threshold]
    sample = pool.sample(n=min(args.n, len(pool)), random_state=args.sample_seed)

    recs, results = [], {}
    for k, idx in enumerate(sample.index):
        r = b.explain(test.loc[[idx]], seed=args.lime_seed)
        results[idx] = r
        true_cat = test.at[idx, ATTACK_COL]
        correct = (r["pred_index"] == int(test.at[idx, TARGET])) if args.stage == "binary" \
            else (r["pred_label"] == true_cat)
        recs.append({
            "order": k, "test_index": int(idx), "true_attack_cat": true_cat,
            "predicted": r["pred_label"], "correct": bool(correct),
            "explained_output": output_label(r), "scale": r["scale"],
            "lime_r2": r["lime"]["r2"], "lime_model_pred": r["lime"]["model_pred"],
            "lime_surrogate_pred": r["lime"]["surrogate_pred"],
            "lime_abs_gap": abs(r["lime"]["model_pred"] - r["lime"]["surrogate_pred"]),
            "shap_base": r["shap"]["base"], "shap_recon": r["shap"]["recon"],
            "model_output": r["shap"]["model_output"], "shap_abs_error": r["shap"]["abs_error"],
            "top3_lime": ", ".join(r["agreement"]["top3_lime"]),
            "top3_shap": ", ".join(r["agreement"]["top3_shap"]),
            "top3_agreement": r["agreement"]["top3_agreement"],
            "direction_agreement": r["agreement"]["direction_agreement"],
            "consensus_top3": ", ".join(r["consensus"]["top3"]),
            "consensus_lime_weight": r["consensus"]["lime_weight"],
            "consensus_conflicts_top3": r["consensus"]["conflicts_in_top3"],
            "consensus_reliability": r["consensus"]["reliability"]})
        print(f"[{args.stage} {k + 1}/{len(sample)}] {output_label(r)}={r['shap']['model_output']:.3f} "
              f"R2={r['lime']['r2']:.3f} agree={r['agreement']['top3_agreement']:.2f} "
              f"reliability={r['consensus']['reliability']}", flush=True)

    df = pd.DataFrame(recs)
    df.to_csv(out / "eval_results.csv", index=False)
    rel = df["consensus_reliability"].value_counts().to_dict()
    (out / "consensus_reliability_counts.json").write_text(json.dumps(rel, indent=2))
    print("Consensus reliability counts:", rel)
    s_all, s_30 = summarize(df), summarize(df[df.order < 30])
    s_all.to_csv(out / f"summary_first{len(df)}.csv"); s_30.to_csv(out / "summary_first30.csv")
    print(f"\n=== {args.stage}: summary (n={len(df)}) ===\n{s_all.round(4)}"
          f"\n\n=== first 30 ===\n{s_30.round(4)}")

    case_info = {}
    for name, row in pick_cases(df).items():
        r = results[int(row.test_index)]
        case_figure(r, f"[{args.stage}] {name}: true={row.true_attack_cat}, predicted={r['pred_label']}, "
                       f"LIME R²={r['lime']['r2']:.3f}, top-3 agreement={r['agreement']['top3_agreement']:.2f}",
                    fig_dir / f"case_{args.stage}_{name}.png")
        case_info[name] = {**{k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()},
                           "class_probabilities": dict(zip(r["class_names"], r["probs"])),
                           "top_feature_values": {f: r["raw_values"][f] for f in set(
                               r["agreement"]["top3_lime"] + r["agreement"]["top3_shap"])},
                           "lime_rules_top3": [r["lime"]["rules"][b.features.index(f)]
                                               for f in r["agreement"]["top3_lime"]],
                           "consensus_status_top3": {f: r["consensus"]["status"][b.features.index(f)]
                                                     for f in r["consensus"]["top3"]}}
    (out / "cases.json").write_text(json.dumps(case_info, indent=2, default=str))
    print("\n=== Representative cases ===\n" + json.dumps(case_info, indent=2, default=str))

    pos = args.stability_row if args.stability_row is not None \
        else int((df.lime_r2 - df.lime_r2.median()).abs().argmin())
    idx = sample.index[pos]
    z = b.encode(test.loc[[idx]])
    target = b.default_target(z)
    stab, top3_sets = [], []
    for s in args.stability_seeds:
        li = b.lime(z, target, seed=s, num_samples=args.stability_num_samples)
        t5 = [b.features[i] for i in top_k(li["weights"], 5)]
        top3_sets.append(set(t5[:3]))
        stab.append({"seed": s, "r2": li["r2"], "surrogate_pred": li["surrogate_pred"],
                     "top5": ", ".join(t5), **{f"w_{f}": li["weights"][b.features.index(f)] for f in t5}})
    stab_df = pd.DataFrame(stab)
    suffix = f"_ns{args.stability_num_samples}" if args.stability_num_samples else ""
    stab_df.to_csv(out / f"seed_stability{suffix}.csv", index=False)
    freq = Counter(f for st in top3_sets for f in st)
    jacc = [len(a & c) / len(a | c) for a, c in combinations(top3_sets, 2)]
    stability = {"test_index": int(idx), "explained_class": b.class_names[target],
                 "num_samples": args.stability_num_samples or b.num_samples,
                 "seeds": args.stability_seeds,
                 "top3_frequency_across_seeds": dict(freq.most_common()),
                 "mean_pairwise_jaccard_top3": float(np.mean(jacc)),
                 "identical_top3_in_all_seeds": all(st == top3_sets[0] for st in top3_sets),
                 "shap_top3_reference": results[idx]["agreement"]["top3_shap"]}
    (out / f"seed_stability{suffix}.json").write_text(json.dumps(stability, indent=2))
    print(f"\n=== Seed stability ===\n{stab_df.round(4).to_string(index=False)}\n{json.dumps(stability, indent=2)}")


if __name__ == "__main__":
    main()