import html
import re
import textwrap

import numpy as np
import pandas as pd
import streamlit as st

from src.config import ARTIFACTS, SEED
from src.descriptions import (ATTACK_DESC, CONSENSUS_TEXT, FEATURE_DESC, FEATURE_NAME, GROUPS,
                              LIMITATIONS, feature_label)
from src.explain import (SCALE_TEXT, TwoStageExplainer, consensus_for, format_value, output_label,
                         plain_language, top_k)

import matplotlib.pyplot as plt

st.set_page_config(page_title="Explainable Intrusion Detection", page_icon="🌸", layout="wide")

# ---------------- look and feel ----------------
ROSE, ROSE_LIGHT, LAVENDER, MIST, INK = "#e75480", "#f6c1d3", "#9b8ec4", "#d9cdd3", "#4a3441"

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": "#e3c6d3", "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg, #fde4ec 0%, #f9d5e5 55%, #efe4f8 100%);
       padding: 1.3rem 1.6rem; border-radius: 20px; margin-bottom: 1.1rem; border: 1px solid #f6cfe0;}
.hero h1 {margin: 0; font-size: 1.85rem; color: #7a2950; font-weight: 700;}
.hero p {margin: .35rem 0 0; color: #6b4a5c; font-size: .98rem;}
.card {background: #ffffff; border: 1px solid #f6d3e0; border-radius: 18px;
       padding: 1.1rem 1.3rem; box-shadow: 0 4px 14px rgba(231, 84, 128, .08);}
.muted {color: #6b4a5c; font-size: .92rem; margin-top: .2rem;}
.verdict {font-size: 2rem; font-weight: 750; color: #7a2950; line-height: 1.2;}
.pill {display: inline-block; padding: .18rem .75rem; border-radius: 999px;
       font-size: .78rem; font-weight: 600; letter-spacing: .02em;}
.pill-attack {background: #e75480; color: #fff;}
.pill-normal {background: #d8f0e3; color: #1f5f3f;}
.pill-High {background: #d8f0e3; color: #1f5f3f;}
.pill-Medium {background: #fff1c9; color: #7a5a00;}
.pill-Low {background: #ffd9e3; color: #8a1c3b;}
.legend {font-size: .8rem; color: #6b4a5c; margin-top: -.3rem;}
.sw {display: inline-block; width: .8rem; height: .8rem; border-radius: 3px;
     margin: 0 .35rem 0 .9rem; vertical-align: -1px;}
.sw:first-child {margin-left: 0;}
.hatch {background: repeating-linear-gradient(45deg, #efe6ea 0 3px, #b9a3ae 3px 4px);}
</style>
""", unsafe_allow_html=True)

LEGEND = ("<div class='legend'>"
          f"<span class='sw' style='background:{ROSE}'></span>raises the score"
          f"<span class='sw' style='background:{LAVENDER}'></span>lowers the score"
          "<span class='sw hatch'></span>methods disagree</div>")


# ---------------- data and model ----------------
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


# ---------------- feature labels ----------------
def value_label(f, value):
    """Chart label: 'Source-to-Destination TTL (sttl) = 254'."""
    return f"{feature_label(f)} = {format_value(value)}"


def rule_label(f, rule):
    """LIME rule text with the raw column name replaced by the descriptive label.
    'sttl > 62.00' -> 'Source-to-Destination TTL (sttl) > 62.00'."""
    return re.sub(rf"\b{re.escape(f)}\b", lambda _m: feature_label(f), rule, count=1)


def _wrap(label, width=38):
    return textwrap.fill(label, width=width, break_on_hyphens=False, break_long_words=False)


# ---------------- charts ----------------
def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def _new_fig(labels):
    """Figure sized for the number of bars plus any extra lines from wrapped labels."""
    lines = sum(lab.count("\n") + 1 for lab in labels)
    fig, ax = plt.subplots(figsize=(7.5, 0.3 * lines + 0.28 * len(labels) + 0.7))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    return fig, ax


def contrib_chart(values, labels, xlabel, k=8):
    values = np.asarray(values, dtype=float)
    idx = top_k(values, k)[::-1]
    names = [_wrap(labels[i]) for i in idx]
    fig, ax = _new_fig(names)
    ax.barh(names, values[idx], height=0.6,
            color=[ROSE if values[i] > 0 else LAVENDER for i in idx])
    ax.axvline(0, color=MIST, lw=1)
    ax.set_xlabel(xlabel)
    fig.tight_layout()
    return fig


def consensus_chart(cons, labels, k=8):
    imp = np.asarray(cons["importance"])
    idx = top_k(imp, k)[::-1]
    names = [_wrap(labels[i]) for i in idx]
    fig, ax = _new_fig(names)
    bars = ax.barh(names, 100 * imp[idx], height=0.6)
    for bar, i in zip(bars, idx):
        if cons["status"][i] == "Conflict":
            bar.set_facecolor("#efe6ea"); bar.set_hatch("///"); bar.set_edgecolor("#b9a3ae")
        elif cons["direction"][i] > 0:
            bar.set_facecolor(ROSE)
        elif cons["direction"][i] < 0:
            bar.set_facecolor(LAVENDER)
        else:
            bar.set_facecolor(MIST)
    ax.set_xlabel("Combined importance (% of total attribution)")
    fig.tight_layout()
    return fig


def prob_chart(combined, k=6):
    items = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)[:k][::-1]
    names, vals = [n for n, _ in items], [v for _, v in items]
    fig, ax = _new_fig(names)
    ax.barh(names, vals, height=0.6,
            color=[ROSE if i == len(vals) - 1 else ROSE_LIGHT for i in range(len(vals))])
    for i, v in enumerate(vals):
        ax.text(v + 0.01, i, f"{v:.1%}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1.15)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    fig.tight_layout()
    return fig


# ---------------- validation and inputs ----------------
def validate(values):
    errors, warns = [], []
    for c in CATS:
        if values[c] not in meta["categories"][c]:
            errors.append(f"**{feature_label(c)}** must be one of the listed options.")
    for f in NUMS:
        v, name = values[f], feature_label(f)
        if v is None or not np.isfinite(v):
            errors.append(f"**{name}** is missing or not a number."); continue
        if v < 0:
            errors.append(f"**{name}** cannot be negative.")
        s = stats[f]
        if s["is_int"] and float(v) != int(v):
            errors.append(f"**{name}** must be a whole number.")
        if v < s["min"] or v > s["max"]:
            warns.append(f"**{name}** = {v:g} is outside the training range [{s['min']:g}, {s['max']:g}]; "
                         "the prediction is an extrapolation.")
    for pk, by in [("spkts", "sbytes"), ("dpkts", "dbytes")]:
        if pk in NUMS and by in NUMS and values[pk] == 0 and values[by] > 0:
            errors.append(f"**{feature_label(by)}** is above 0 but **{feature_label(pk)}** is 0: "
                          "bytes cannot be sent without packets.")
    return errors, warns


def number_widget(container, f):
    s = stats[f]
    help_ = f"{FEATURE_DESC.get(f, f)}. Training range: {s['min']:g} to {s['max']:g}."
    if s["is_int"]:
        container.number_input(feature_label(f), min_value=0, step=1, key=f"in_{f}", help=help_)
    else:
        container.number_input(feature_label(f), min_value=0.0, format="%.6f", key=f"in_{f}", help=help_)


# ---------------- result pieces ----------------
def verdict_card(res):
    r1 = res["stage1"]
    p, is_attack, label = r1["probs"][1], r1["pred_index"] == 1, res["final_label"]
    pill = ("<span class='pill pill-attack'>Attack</span>" if is_attack
            else "<span class='pill pill-normal'>Normal</span>")
    parts = ["<div class='card'><div class='muted'>Final prediction</div>",
             f"<div class='verdict'>{html.escape(label)}</div>",
             f"<div style='margin:.35rem 0 .6rem'>{pill}</div>",
             f"<div class='muted'>Chance of attack (Step 1): <b>{p:.1%}</b></div>"]
    if is_attack:
        top = max(res["type_probs"], key=res["type_probs"].get)
        parts.append(f"<div class='muted'>Most likely type (Step 2): <b>{html.escape(top)}</b> "
                     f"({res['type_probs'][top]:.1%} of attack probability)</div>")
    true = st.session_state.true_info
    if true:
        mark = "✓ matches" if true == label else "✗ differs"
        parts.append(f"<div class='muted' style='margin-top:.6rem'>True class of this example: "
                     f"<b>{html.escape(true)}</b> · {mark}</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_stage(r):
    c = r["consensus"]
    scale = "probability scale" if r["scale"] == "probability" else "raw-score scale (not a probability)"
    st.markdown(f"Explaining **{output_label(r)}** · {scale} &nbsp; "
                f"<span class='pill pill-{c['reliability']}'>Reliability: {c['reliability']}</span>",
                unsafe_allow_html=True)

    labels = [value_label(f, r["raw_values"][f]) for f in r["features"]]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("**What drove this result** (SHAP and LIME combined)")
        show(consensus_chart(c, labels))
        st.markdown(LEGEND, unsafe_allow_html=True)
    with right:
        st.markdown("**Top 3 drivers**")
        for i in top_k(c["importance"], 3):
            f = r["features"][i]
            if c["status"][i] == "Conflict":
                effect = "important, but the methods disagree on its direction"
            else:
                effect = "raises the score" if c["direction"][i] > 0 else "lowers the score"
            st.markdown(f"- **{feature_label(f)}** = {format_value(r['raw_values'][f])}: {effect}")
        m1, m2 = st.columns(2)
        m1.metric("LIME fit (R²)", f"{r['lime']['r2']:.2f}")
        m2.metric("SHAP error", f"{r['shap']['abs_error']:.1e}")
        m3, m4 = st.columns(2)
        m3.metric("Top-3 agreement", f"{r['agreement']['top3_agreement']:.2f}")
        da = r["agreement"]["direction_agreement"]
        m4.metric("Same direction", "n/a" if np.isnan(da) else f"{da:.2f}")
        if r["lime"]["r2"] < 0.3:
            st.caption("⚠️ LIME fits loosely around this record, so its half of the view is less "
                       "dependable. Try the balance slider in Settings to see if the drivers change.")

    xlabel = f"Contribution to {output_label(r)}"
    with st.expander("SHAP details"):
        st.caption(f"Scale: {SCALE_TEXT[r['scale']]}")
        sh = r["shap"]
        m = st.columns(4)
        m[0].metric("Baseline E[f(x)]", f"{sh['base']:.4f}")
        m[1].metric("Reconstructed output", f"{sh['recon']:.4f}")
        m[2].metric("Model output", f"{sh['model_output']:.4f}")
        m[3].metric("|Reconstruction error|", f"{sh['abs_error']:.2e}")
        show(contrib_chart(sh["values"], labels, xlabel))

    with st.expander("LIME details"):
        li = r["lime"]
        m = st.columns(4)
        m[0].metric("Local weighted fidelity R²", f"{li['r2']:.3f}")
        m[1].metric("Black-box output", f"{li['model_pred']:.4f}")
        m[2].metric("Surrogate output", f"{li['surrogate_pred']:.4f}")
        m[3].metric("Surrogate intercept", f"{li['intercept']:.4f}")
        rules = [rule_label(f, li["rules"].get(i, f)) for i, f in enumerate(r["features"])]
        show(contrib_chart(li["weights"], rules, xlabel))

    with st.expander("How SHAP and LIME compare"):
        ag = r["agreement"]
        st.table(pd.DataFrame({"Rank": [1, 2, 3],
                               "LIME top-3": [feature_label(f) for f in ag["top3_lime"]],
                               "SHAP top-3": [feature_label(f) for f in ag["top3_shap"]]}))
        if ag["detail"]:
            detail = pd.DataFrame(ag["detail"])
            detail["feature"] = detail["feature"].map(feature_label)
            st.dataframe(detail, hide_index=True)
        direction_text = {1: "towards", -1: "away", 0: "contested"}
        cons_df = pd.DataFrame({
            "feature": [feature_label(f) for f in r["features"]],
            "value": [format_value(r["raw_values"][f]) for f in r["features"]],
            "SHAP share %": np.round(100 * c["shap_share"], 1),
            "LIME share %": np.round(100 * c["lime_share"], 1),
            "importance %": np.round(100 * c["importance"], 1),
            "direction": [direction_text[int(d)] for d in c["direction"]],
            "status": c["status"],
        }).sort_values("importance %", ascending=False).head(10)
        st.dataframe(cons_df, hide_index=True)
        st.markdown(CONSENSUS_TEXT)


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown("### 🌸 Intrusion Explainer")
    st.caption("Load an example or describe a connection, then click **Predict and explain**.")
    if st.button("Load random test example", type="primary", use_container_width=True):
        row = get_examples().sample(1).iloc[0]
        set_inputs(row)
        st.session_state.true_info = row["attack_cat"]
        st.session_state.result = None
    if st.button("Reset to typical values", use_container_width=True):
        set_inputs(typical_values())
        st.session_state.true_info, st.session_state.result = None, None
    if st.session_state.true_info:
        st.info(f"Example loaded. True class: **{st.session_state.true_info}**")
    with st.expander("Settings"):
        target_choice = st.selectbox("Attack type to explain (Step 2)", ["Predicted type"] + TYPES)
        force2 = st.checkbox("Run Step 2 even if Step 1 predicts Normal")
        lime_seed = st.number_input("LIME random seed", min_value=0, max_value=10_000, value=SEED, step=1)
        lime_weight = st.slider("Consensus balance: LIME's weight", 0.0, 1.0, 0.5, 0.05,
                                help="0 = SHAP only, 1 = LIME only, 0.5 = equal say (default).")
    st.caption(f"Models: {system.s1.meta['model_name']} (Step 1) · {system.s2.meta['model_name']} (Step 2)")


# ---------------- main page ----------------
st.markdown("<div class='hero'><h1>Explainable Network Intrusion Detection</h1>"
            "<p>Is this connection an attack, what kind, and why? Two models decide; "
            "SHAP and LIME explain.</p></div>", unsafe_allow_html=True)

with st.expander("Connection record", expanded=st.session_state.result is None):
    with st.form("record", border=False):
        cols = st.columns(max(len(CATS), 1))
        for col, c in zip(cols, CATS):
            col.selectbox(feature_label(c), meta["categories"][c], key=f"in_{c}",
                          help=FEATURE_DESC.get(c, ""))
        groups = {**GROUPS, "Other": [f for f in NUMS if not any(f in g for g in GROUPS.values())]}
        names = [g for g, fs in groups.items() if any(f in NUMS for f in fs)]
        for tab, g in zip(st.tabs(names), names):
            with tab:
                feats = [f for f in groups[g] if f in NUMS]
                gcols = st.columns(3)
                for i, f in enumerate(feats):
                    number_widget(gcols[i % 3], f)
        submitted = st.form_submit_button("Predict and explain", type="primary", use_container_width=True)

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

    if st.session_state.warnings:
        with st.expander(f"⚠️ {len(st.session_state.warnings)} input warning(s)", expanded=True):
            for w in st.session_state.warnings:
                st.markdown(f"- {w}")

    top_left, top_right = st.columns([1.1, 1.4], gap="large")
    with top_left:
        verdict_card(res)
    with top_right:
        st.markdown("**Class probabilities**")
        show(prob_chart(res["combined"]))
        with st.expander("All 10 class probabilities"):
            prob_df = pd.DataFrame({
                "Class": list(res["combined"].keys()),
                "Overall probability": list(res["combined"].values()),
                "P(type | Attack)": [np.nan] + [res["type_probs"][t] for t in TYPES]}).round(4)
            st.dataframe(prob_df, hide_index=True)
            st.caption("Overall P(type) = P(Attack) × P(type | Attack); P(Normal) = 1 − P(Attack). "
                       "The decision follows the two steps: Attack if P(Attack) ≥ 0.5, then the most "
                       "likely attack type.")

    st.write("")
    r1, r2 = res["stage1"], res["stage2"]
    t0, t1, t2 = st.tabs(["💬 Summary", "Step 1 · Attack or normal?", "Step 2 · Which attack?"])
    with t0:
        st.markdown(plain_language(res, FEATURE_NAME, ATTACK_DESC))
        st.caption("These explanations show what the model relied on, not proof of what happened.")
        with st.expander("Limitations of these explanations"):
            st.markdown(LIMITATIONS.replace("**Limitations of these explanations**", ""))
    with t1:
        render_stage(r1)
    with t2:
        if r2:
            render_stage(r2)
        else:
            st.info("Step 1 predicted Normal, so the attack-type step was not run. "
                    "Open Settings in the sidebar and tick 'Run Step 2 even if Step 1 predicts Normal' "
                    "to see it anyway.")
else:
    st.markdown("<div class='card'>👈 Load a random example from the sidebar, or fill in the "
                "connection record above, then click <b>Predict and explain</b>.</div>",
                unsafe_allow_html=True)