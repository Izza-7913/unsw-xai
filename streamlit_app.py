import numpy as np
import pandas as pd
import streamlit as st

from src.config import ARTIFACTS, SEED
from src.descriptions import ATTACK_DESC, CONSENSUS_TEXT, FEATURE_DESC, GROUPS, LIMITATIONS
from src.explain import (SCALE_TEXT, TwoStageExplainer, consensus_for, format_value, output_label,
                         plain_language, plot_consensus, plot_contributions)

st.set_page_config(page_title="Explainable Intrusion Detection", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Loading saved models and explainers…")
def get_system():
    return TwoStageExplainer()   # loads artifacts only; no training


@st.cache_data
def get_examples():
    return pd.read_csv(ARTIFACTS / "examples.csv", keep_default_na=False,
                       dtype={"proto": str, "service": str, "state": str})


system = get_system()
meta = system.meta
stats = meta["feature_stats"]
CATS, NUMS = meta["cat_cols"], meta["num_cols"]
TYPES = system.s2.class_names


def normalize_cat(c, v):
    """Rare raw categories are grouped as 'other', exactly like the model's preprocessing."""
    v, options = str(v), meta["categories"][c]
    if v in options:
        return v
    return "other" if "other" in options else options[0]


def widget_value(f, v):
    if f in CATS:
        return normalize_cat(f, v)
    return int(round(float(v))) if stats[f]["is_int"] else float(v)


def set_inputs(values):
    for f in CATS + NUMS:
        st.session_state[f"in_{f}"] = widget_value(f, values[f])


def typical_values():
    return {**{c: stats[c]["mode"] for c in CATS}, **{n: stats[n]["median"] for n in NUMS}}


if "initialised" not in st.session_state:
    set_inputs(typical_values())
    st.session_state.update(initialised=True, true_info=None, result=None, warnings=[])

# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🛡️ Intrusion Explainer")
    st.write(f"Step 1 (Normal vs Attack): **{system.s1.meta['model_name']}**")
    st.write(f"Step 2 (attack type): **{system.s2.meta['model_name']}**")
    if st.button("🎲 Load random test example", use_container_width=True):
        row = get_examples().sample(1).iloc[0]
        set_inputs(row)
        st.session_state.true_info = row["attack_cat"]
        st.session_state.result = None
    if st.button("↺ Reset to typical values", use_container_width=True):
        set_inputs(typical_values())
        st.session_state.true_info, st.session_state.result = None, None
    if st.session_state.true_info:
        st.info(f"Loaded test example. True class: **{st.session_state.true_info}**")
    lime_seed = st.number_input("LIME random seed", min_value=0, max_value=10_000, value=SEED, step=1)
    lime_weight = st.slider("Consensus balance: LIME's weight", 0.0, 1.0, 0.5, 0.05,
                            help="0 = SHAP only, 1 = LIME only, 0.5 = equal say (default).")
    st.caption("Red = pushes towards the explained class, blue = pushes away, "
               "grey hatched = the methods disagree.")


# ---------------- validation and inputs ----------------
def validate(values):
    errors, warns = [], []
    for c in CATS:
        if values[c] not in meta["categories"][c]:
            errors.append(f"'{c}' must be one of the listed options.")
    for f in NUMS:
        v = values[f]
        if v is None or not np.isfinite(v):
            errors.append(f"'{f}' is missing or not a number."); continue
        if v < 0:
            errors.append(f"'{f}' cannot be negative.")
        s = stats[f]
        if s["is_int"] and float(v) != int(v):
            errors.append(f"'{f}' must be a whole number.")
        if v < s["min"] or v > s["max"]:
            warns.append(f"'{f}' = {v:g} is outside the training range [{s['min']:g}, {s['max']:g}]; "
                         "the prediction is an extrapolation.")
    for pk, by in [("spkts", "sbytes"), ("dpkts", "dbytes")]:
        if pk in NUMS and by in NUMS and values[pk] == 0 and values[by] > 0:
            errors.append(f"'{by}' > 0 but '{pk}' = 0: bytes cannot be sent without packets.")
    return errors, warns


def number_widget(container, f):
    s = stats[f]
    help_ = f"{FEATURE_DESC.get(f, f)}. Training range: {s['min']:g} to {s['max']:g}."
    if s["is_int"]:
        container.number_input(f, min_value=0, step=1, key=f"in_{f}", help=help_)
    else:
        container.number_input(f, min_value=0.0, format="%.6f", key=f"in_{f}", help=help_)


# ---------------- one stage's explanation ----------------
def render_stage(r):
    xlabel = f"Contribution to {output_label(r)}"
    st.markdown(f"**Explained output:** {output_label(r)}  \n**Scale:** {SCALE_TEXT[r['scale']]}")

    # Consensus (middle ground)
    st.markdown("#### Consensus view (middle ground between SHAP and LIME)")
    c = r["consensus"]
    st.markdown(f"**Consensus top-3:** {', '.join(c['top3'])}  \n"
                f"**Reliability:** {c['reliability']}  \n"
                f"**Balance:** {1 - c['lime_weight']:.0%} SHAP / {c['lime_weight']:.0%} LIME (adjust in the sidebar)")
    if r["lime"]["r2"] < 0.3:
        st.warning(f"LIME fits poorly around this record (R² = {r['lime']['r2']:.2f}), so its half of the "
                   "consensus is less dependable. Compare with the SHAP view below, or move the slider "
                   "to see whether the top features change.")
    labels = [f"{f} = {format_value(r['raw_values'][f])} [{c['status'][i]}]"
              for i, f in enumerate(r["features"])]
    st.pyplot(plot_consensus(c, labels, "Consensus: top 10 features"), clear_figure=True)
    st.caption("Bar length = how important both methods consider the feature. Red = pushes towards the "
               "explained class, blue = pushes away, grey hatched = the methods disagree on direction.")
    direction_text = {1: "towards", -1: "away", 0: "contested"}
    cons_df = pd.DataFrame({
        "feature": r["features"],
        "value": [format_value(r["raw_values"][f]) for f in r["features"]],
        "SHAP share %": np.round(100 * c["shap_share"], 1),
        "LIME share %": np.round(100 * c["lime_share"], 1),
        "importance %": np.round(100 * c["importance"], 1),
        "direction": [direction_text[int(d)] for d in c["direction"]],
        "status": c["status"],
    })
    cons_df = cons_df.sort_values("importance %", ascending=False).head(10)
    st.dataframe(cons_df, hide_index=True)
    with st.expander("How the consensus is computed"):
        st.markdown(CONSENSUS_TEXT)
    st.divider()

    # SHAP
    st.markdown("#### SHAP")
    sh = r["shap"]
    m = st.columns(4)
    m[0].metric("Baseline E[f(x)]", f"{sh['base']:.4f}")
    m[1].metric("Reconstructed output", f"{sh['recon']:.4f}")
    m[2].metric("Model output", f"{sh['model_output']:.4f}")
    m[3].metric("|Reconstruction error|", f"{sh['abs_error']:.2e}")
    shap_labels = [f"{f} = {format_value(r['raw_values'][f])}" for f in r["features"]]
    st.pyplot(plot_contributions(sh["values"], shap_labels, "SHAP: top 10 contributions", xlabel),
              clear_figure=True)

    # LIME
    st.markdown("#### LIME")
    li = r["lime"]
    m = st.columns(4)
    m[0].metric("Local weighted fidelity R²", f"{li['r2']:.3f}")
    m[1].metric("Black-box output", f"{li['model_pred']:.4f}")
    m[2].metric("Surrogate output", f"{li['surrogate_pred']:.4f}")
    m[3].metric("Surrogate intercept", f"{li['intercept']:.4f}")
    rules = [li["rules"].get(i, f) for i, f in enumerate(r["features"])]
    st.pyplot(plot_contributions(li["weights"], rules, "LIME: top 10 local weights", xlabel), clear_figure=True)

    # Agreement
    st.markdown("#### Agreement between LIME and SHAP")
    ag = r["agreement"]
    m = st.columns(2)
    m[0].metric("Top-3 feature agreement", f"{ag['top3_agreement']:.2f}")
    da = ag["direction_agreement"]
    m[1].metric("Directional agreement (shared features)", "n/a" if np.isnan(da) else f"{da:.2f}")
    st.table(pd.DataFrame({"Rank": [1, 2, 3], "LIME top-3": ag["top3_lime"], "SHAP top-3": ag["top3_shap"]}))
    if ag["detail"]:
        st.dataframe(pd.DataFrame(ag["detail"]), hide_index=True)
    st.caption("Both methods explain the same output of the same model over the same original features.")


# ---------------- main page ----------------
st.title("Explainable Network Intrusion Detection")
st.caption("Step 1 decides whether a connection is normal or an attack. Step 2 identifies the attack type. "
           "Both steps are explained with SHAP, LIME and a consensus of the two.")

with st.form("record"):
    cols = st.columns(max(len(CATS), 1))
    for col, c in zip(cols, CATS):
        col.selectbox(f"{c} ({FEATURE_DESC.get(c, '')})", meta["categories"][c], key=f"in_{c}")
    groups = {**GROUPS, "Other": [f for f in NUMS if not any(f in g for g in GROUPS.values())]}
    for gname, feats in groups.items():
        feats = [f for f in feats if f in NUMS]
        if not feats:
            continue
        with st.expander(gname, expanded=(gname == "Connection basics")):
            gcols = st.columns(3)
            for i, f in enumerate(feats):
                number_widget(gcols[i % 3], f)
    o1, o2 = st.columns(2)
    target_choice = o1.selectbox("Attack type to explain in Step 2", ["Predicted type"] + TYPES)
    force2 = o2.checkbox("Run Step 2 even if Step 1 predicts Normal")
    submitted = st.form_submit_button("Predict and explain", type="primary")

if submitted:
    values = {f: st.session_state[f"in_{f}"] for f in CATS + NUMS}
    errors, warns = validate(values)
    if errors:
        for e in errors:
            st.error(e)
        st.session_state.result = None
    else:
        st.session_state.warnings = warns
        target2 = None if target_choice == "Predicted type" else TYPES.index(target_choice)
        with st.spinner("Computing predictions and explanations…"):
            st.session_state.result = system.explain(pd.DataFrame([values]), seed=int(lime_seed),
                                                     target2=target2, force_stage2=force2)

res = st.session_state.result
if res:
    for key in ("stage1", "stage2"):
        if res[key]:
            res[key]["consensus"] = consensus_for(res[key], lime_weight)
    for w in st.session_state.warnings:
        st.warning(w)
    r1, r2 = res["stage1"], res["stage2"]
    c = st.columns(4)
    c[0].metric("Final prediction", res["final_label"])
    c[1].metric("P(Attack), Step 1", f"{r1['probs'][1]:.4f}")
    if r1["pred_index"] == 1:
        top = max(res["type_probs"], key=res["type_probs"].get)
        c[2].metric("Most likely attack type", top, f"P(type | Attack) = {res['type_probs'][top]:.3f}",
                    delta_color="off")
    c[3].metric("True class (example)", st.session_state.true_info or "unknown")

    st.subheader("Predicted class probabilities")
    prob_df = pd.DataFrame({"Class": list(res["combined"].keys()),
                            "Overall probability": list(res["combined"].values()),
                            "P(type | Attack)": [np.nan] + [res["type_probs"][t] for t in TYPES]}).round(4)
    pc1, pc2 = st.columns([2, 3])
    pc1.dataframe(prob_df, hide_index=True)
    pc2.bar_chart(prob_df.set_index("Class")["Overall probability"])
    st.caption("Overall P(type) = P(Attack) × P(type | Attack); P(Normal) = 1 − P(Attack). The final decision "
               "follows the two steps: Attack if P(Attack) ≥ 0.5, then the most likely attack type.")

    t1, t2, t3 = st.tabs(["Step 1: Normal vs Attack", "Step 2: Attack type", "Plain-language summary"])
    with t1:
        render_stage(r1)
    with t2:
        if r2:
            render_stage(r2)
        else:
            st.info("Step 1 predicted Normal, so the attack-type step was not run. "
                    "Tick 'Run Step 2 even if Step 1 predicts Normal' to see it anyway.")
    with t3:
        st.markdown(plain_language(res, FEATURE_DESC, ATTACK_DESC))
        st.markdown(LIMITATIONS)
else:
    st.info("Load an example or enter values, then click **Predict and explain**.")