import streamlit as st
import pandas as pd
import numpy as np
import ast
import json
import os
import random
import time
from datetime import datetime
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import fpgrowth, association_rules

# ═══════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Dota 2 Meta Analyzer",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ═══════════════════════════════════════════════════════════════════════
# STEAM / DOTA 2 THEME CSS
# ═══════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Motiva+Sans:wght@400;700&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

/* ── Global: Steam dark background ── */
.stApp {
    background: #1b2838 !important;
    color: #c7d5e0 !important;
    font-family: 'Inter', 'Motiva Sans', Arial, sans-serif;
}

/* Force all text to Steam light gray */
.stApp p, .stApp span, .stApp li, .stApp div, .stApp label {
    color: #c7d5e0 !important;
}
.stApp strong, .stApp b {
    color: #ffffff !important;
}

/* ── Headers: Steam blue accent ── */
h1, h2, h3, h4 {
    color: #66c0f4 !important;
    font-family: 'Inter', 'Motiva Sans', Arial, sans-serif !important;
    font-weight: 700 !important;
    -webkit-text-fill-color: #66c0f4 !important;
}
.stApp h1 { font-size: 1.8rem; }
.stApp h2 { font-size: 1.4rem; }

/* ── Subheaders ── */
[data-testid="stSubheader"] {
    color: #66c0f4 !important;
}

/* ── Metric cards: Steam card style ── */
[data-testid="stMetric"] {
    background: linear-gradient(180deg, #2a475e, #1b2838);
    border: 1px solid #3d6c8e;
    border-radius: 4px;
    padding: 14px;
    box-shadow: 0 2px 6px rgba(0, 0, 0, 0.4);
}
[data-testid="stMetricValue"] {
    color: #66c0f4 !important;
    font-weight: 700 !important;
}
[data-testid="stMetricLabel"] {
    color: #8f98a0 !important;
    font-weight: 600 !important;
    text-transform: uppercase;
    font-size: 0.75rem !important;
    letter-spacing: 0.5px;
}

/* ── Sidebar: darker Steam nav ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #171a21, #1b2838) !important;
    border-right: 1px solid #2a475e;
}
[data-testid="stSidebar"] * {
    color: #c7d5e0 !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #66c0f4 !important;
    -webkit-text-fill-color: #66c0f4 !important;
}
[data-testid="stSidebar"] hr {
    border-color: #2a475e !important;
}

/* ── Tabs: Steam nav style ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 2px;
    background: #171a21;
    border-radius: 2px;
    padding: 2px;
    border-bottom: 2px solid #2a475e;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 2px 2px 0 0;
    color: #8f98a0 !important;
    font-weight: 600;
    padding: 8px 16px;
    font-size: 0.85rem;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #c7d5e0 !important;
    background: #2a475e;
}
.stTabs [aria-selected="true"] {
    background: #2a475e !important;
    color: #66c0f4 !important;
    border-top: 2px solid #66c0f4;
}

/* ── Buttons: Steam green ── */
.stButton > button {
    background: linear-gradient(180deg, #799905, #536904) !important;
    color: #d2efa9 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 2px !important;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    font-size: 0.8rem !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    background: linear-gradient(180deg, #a4d007, #799905) !important;
    color: #ffffff !important;
}

/* ── Expanders ── */
[data-testid="stExpander"] {
    background: #2a475e;
    border: 1px solid #3d6c8e;
    border-radius: 2px;
}
[data-testid="stExpander"] summary span {
    color: #c7d5e0 !important;
    font-weight: 600;
}

/* ── DataFrames ── */
[data-testid="stDataFrame"] {
    border: 1px solid #2a475e;
    border-radius: 2px;
}

/* ── Alerts: toned for dark bg ── */
.stAlert {
    border-radius: 2px !important;
}

/* ── Select boxes, sliders, inputs ── */
[data-testid="stSelectbox"] label,
[data-testid="stMultiSelect"] label,
[data-testid="stSlider"] label {
    color: #8f98a0 !important;
}

/* ── Hero banner: Dota 2 themed ── */
.hero-banner {
    background: linear-gradient(135deg, #171a21 0%, #2a475e 60%, #1b2838 100%);
    border: 1px solid #3d6c8e;
    border-bottom: 3px solid #66c0f4;
    border-radius: 2px;
    padding: 20px 32px;
    margin-bottom: 20px;
    text-align: center;
}
.hero-banner h1 {
    font-size: 2rem;
    margin-bottom: 4px;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
    letter-spacing: 2px;
    text-transform: uppercase;
}
.hero-banner p {
    color: #8f98a0 !important;
    font-size: 0.95rem;
    font-weight: 400;
    letter-spacing: 1px;
}

/* ── Stat badges ── */
.stat-badge {
    display: inline-block;
    background: #2a475e;
    border: 1px solid #3d6c8e;
    border-radius: 2px;
    padding: 4px 12px;
    margin: 2px 4px;
    font-size: 0.8rem;
    color: #c7d5e0;
    font-weight: 600;
}
.stat-badge.gold {
    border-color: #66c0f4;
    color: #66c0f4;
}
.stat-badge.green {
    border-color: #a4d007;
    color: #a4d007;
}
.stat-badge.purple {
    border-color: #b28be6;
    color: #b28be6;
}

/* ── Dividers ── */
hr {
    border-color: #2a475e !important;
}

/* ── Progress bars ── */
[data-testid="stProgress"] > div > div {
    background-color: #66c0f4 !important;
}
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════

def score_rules(rules_df):
    """Custom multi-metric scoring: weighted combination of lift, confidence, support, conviction."""
    conv = rules_df["conviction"].replace([np.inf, -np.inf], 10).clip(upper=10)
    rules_df["score"] = (
        0.4 * rules_df["lift"] +
        0.3 * rules_df["confidence"] +
        0.2 * rules_df["support"] +
        0.1 * conv
    )
    return rules_df.sort_values("score", ascending=False)


def run_mining(transactions, min_support=0.05, min_confidence=0.4):
    """Run FP-Growth frequent pattern mining and generate association rules."""
    if len(transactions) < 10:
        return None, None
    te = TransactionEncoder()
    encoded = pd.DataFrame(
        te.fit_transform(transactions),
        columns=te.columns_
    )
    fi = fpgrowth(encoded, min_support=min_support, use_colnames=True)
    if len(fi) == 0:
        return None, None
    rules = association_rules(fi, metric="confidence", min_threshold=min_confidence)
    if len(rules) == 0:
        return fi, None
    rules = score_rules(rules)
    return fi, rules


def detect_drift(old_rules, new_rules, threshold=0.05):
    """Detect significant changes in rule support between iterations."""
    if old_rules is None or new_rules is None:
        return []
    drift = []
    old_dict = {}
    for _, r in old_rules.iterrows():
        key = str(sorted(list(r["antecedents"])))
        old_dict[key] = r["support"]
    for _, r in new_rules.iterrows():
        key = str(sorted(list(r["antecedents"])))
        if key in old_dict:
            change = r["support"] - old_dict[key]
            if abs(change) > threshold:
                drift.append({
                    "rule": key,
                    "old_support": round(old_dict[key], 4),
                    "new_support": round(r["support"], 4),
                    "change": round(change, 4),
                    "status": "RISING" if change > 0 else "FALLING"
                })
    return drift


def auto_tune_thresholds(transactions, target_min=15, target_max=50, target_lift=1.5):
    """
    Intelligent auto-threshold selection.
    Uses run_mining directly for each combo to ensure consistency.
    Selects the combo that produces the best rule quality within target range.
    """
    support_range = [0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
    confidence_range = [0.2, 0.3, 0.4, 0.5, 0.6]

    best_combo = None
    best_score = -1
    results_log = []

    for sup in support_range:
        for conf in confidence_range:
            try:
                fi_test, rules_test = run_mining(transactions, min_support=sup, min_confidence=conf)
                n_rules = len(rules_test) if rules_test is not None else 0
                avg_lift = rules_test["lift"].mean() if rules_test is not None and n_rules > 0 else 0

                results_log.append({
                    "support": sup, "confidence": conf,
                    "n_rules": n_rules, "avg_lift": round(avg_lift, 3),
                    "score": 0, "in_target": False
                })

                if n_rules == 0:
                    continue

                in_range = target_min <= n_rules <= target_max
                quality = avg_lift if avg_lift >= target_lift else avg_lift * 0.5
                combo_score = quality * (2 if in_range else 0.5) * (n_rules / max(target_min, 1))

                results_log[-1]["score"] = round(combo_score, 3)
                results_log[-1]["in_target"] = in_range

                if combo_score > best_score:
                    best_score = combo_score
                    best_combo = (sup, conf, n_rules, avg_lift)
            except Exception:
                continue

    # If nothing was found, try very low thresholds as fallback
    if best_combo is None:
        fallback_pairs = [(0.01, 0.1), (0.015, 0.15), (0.02, 0.2), (0.03, 0.3)]
        for f_sup, f_conf in fallback_pairs:
            try:
                _, rules_fb = run_mining(transactions, min_support=f_sup, min_confidence=f_conf)
                if rules_fb is not None and len(rules_fb) > 0:
                    return f_sup, f_conf, results_log, f"Fallback: min_support={f_sup}, min_confidence={f_conf} ({len(rules_fb)} rules)."
            except Exception:
                continue
        # Absolute last resort
        return 0.01, 0.1, results_log, "Using minimum thresholds (0.01/0.1)."

    # Validate the chosen combo actually works
    _, validation_rules = run_mining(transactions, min_support=best_combo[0], min_confidence=best_combo[1])
    if validation_rules is None or len(validation_rules) == 0:
        # Selected combo failed on re-run, use lowest working thresholds
        for entry in sorted(results_log, key=lambda x: x["support"]):
            if entry["n_rules"] > 0:
                return entry["support"], entry["confidence"], results_log, f"Validated fallback: min_support={entry['support']}, min_confidence={entry['confidence']} ({entry['n_rules']} rules)."
        return 0.01, 0.1, results_log, "Using minimum thresholds (0.01/0.1)."

    reason = (
        f"Selected min_support={best_combo[0]}, min_confidence={best_combo[1]} -> "
        f"{best_combo[2]} rules, avg lift={best_combo[3]:.2f}. "
        f"{'Within' if target_min <= best_combo[2] <= target_max else 'Outside'} target range [{target_min}-{target_max}]."
    )
    return best_combo[0], best_combo[1], results_log, reason


def test_rule_stability(transactions, rules, n_bootstrap=5, sample_frac=0.8, min_sup=0.05, min_conf=0.4):
    """
    Bootstrap stability test: how many of the top-10 rules survive across subsamples.
    Returns stability score (fraction) and details.
    """
    if rules is None or len(rules) == 0:
        return 0, [], "No rules to test."

    top_n = min(10, len(rules))
    top_rules_keys = set()
    for _, r in rules.head(top_n).iterrows():
        key = (frozenset(r["antecedents"]), frozenset(r["consequents"]))
        top_rules_keys.add(key)

    survival_count = {k: 0 for k in top_rules_keys}

    for i in range(n_bootstrap):
        n_sample = int(len(transactions) * sample_frac)
        sample = random.sample(transactions, n_sample)
        _, sample_rules = run_mining(sample, min_support=min_sup, min_confidence=min_conf)
        if sample_rules is None:
            continue
        for _, r in sample_rules.iterrows():
            key = (frozenset(r["antecedents"]), frozenset(r["consequents"]))
            if key in survival_count:
                survival_count[key] += 1

    stable_rules = sum(1 for v in survival_count.values() if v >= (n_bootstrap // 2 + 1))
    stability_score = stable_rules / top_n if top_n > 0 else 0

    details = []
    for k, v in survival_count.items():
        details.append({
            "antecedents": ", ".join(sorted(k[0])),
            "consequents": ", ".join(sorted(k[1])),
            "appearances": f"{v}/{n_bootstrap}",
            "stable": "YES" if v >= (n_bootstrap // 2 + 1) else "NO"
        })

    return stability_score, details, f"{stable_rules}/{top_n} top rules are stable across {n_bootstrap} bootstrap samples ({sample_frac:.0%} each)."


def save_model_version(rules, fi, iteration, dataset_name):
    """Save current model state to a JSON file for versioning."""
    os.makedirs("models", exist_ok=True)
    filepath = f"models/model_v{iteration}.json"

    model_data = {
        "rules": [],
        "_meta": {
            "iteration": iteration,
            "dataset": dataset_name,
            "timestamp": datetime.now().isoformat(),
            "total_transactions": len(st.session_state.transactions),
            "n_rules": len(rules) if rules is not None else 0,
            "n_itemsets": len(fi) if fi is not None else 0
        }
    }

    if rules is not None and len(rules) > 0:
        export_rules = rules.head(50).copy() # Save more rules
        for col in ["antecedents", "consequents"]:
            export_rules[col] = export_rules[col].apply(lambda x: list(x))

        cols_to_save = ["antecedents", "consequents", "support", "confidence", "lift",
                        "leverage", "conviction", "score"]
        available_cols = [c for c in cols_to_save if c in export_rules.columns]
        model_data["rules"] = export_rules[available_cols].to_dict(orient="records")

    with open(filepath, "w") as f:
        json.dump(model_data, f, indent=2, default=str)

    return filepath


def get_dataset_stats(transactions):
    """Compute summary statistics for a transaction dataset."""
    if not transactions:
        return {"count": 0, "unique_items": 0, "avg_size": 0, "min_size": 0, "max_size": 0}
    sizes = [len(t) for t in transactions]
    all_items = set(i for t in transactions for i in t)
    return {
        "count": len(transactions),
        "unique_items": len(all_items),
        "avg_size": round(np.mean(sizes), 1),
        "min_size": min(sizes),
        "max_size": max(sizes)
    }


# ═══════════════════════════════════════════════════════════════════════
# LOAD DATA
# ═══════════════════════════════════════════════════════════════════════

@st.cache_data
def load_base_data(path):
    """Load and parse a CSV transaction dataset."""
    df = pd.read_csv(path)
    df["items"] = df["items"].apply(ast.literal_eval)
    return df["items"].tolist()


# ═══════════════════════════════════════════════════════════════════════
# SESSION STATE INITIALIZATION
# ═══════════════════════════════════════════════════════════════════════

if "ds_states" not in st.session_state:
    st.session_state.ds_states = {
        "Dataset A": {
            "transactions": load_base_data("data/dataset_A.csv") if os.path.exists("data/dataset_A.csv") else [],
            "iteration": 1,
            "history": [],
            "last_rules": None,
            "iteration_metrics": [],
            "min_support": 0.01,
            "min_confidence": 0.05,
            "auto_tune": False
        },
        "Dataset B": {
            "transactions": load_base_data("data/dataset_B.csv") if os.path.exists("data/dataset_B.csv") else [],
            "iteration": 1,
            "history": [],
            "last_rules": None,
            "iteration_metrics": [],
            "min_support": 0.01,
            "min_confidence": 0.05,
            "auto_tune": False
        },
        "Combined (A+B)": {
            "transactions": (load_base_data("data/dataset_A.csv") if os.path.exists("data/dataset_A.csv") else []) + 
                           (load_base_data("data/dataset_B.csv") if os.path.exists("data/dataset_B.csv") else []),
            "iteration": 1,
            "history": [],
            "last_rules": None,
            "iteration_metrics": [],
            "min_support": 0.01,
            "min_confidence": 0.05,
            "auto_tune": False
        }
    }

if "dataset_choice" not in st.session_state:
    st.session_state.dataset_choice = "Dataset A"

# Helper to sync current state with the active dictionary entry
def sync_ds_state():
    ds = st.session_state.dataset_choice
    state = st.session_state.ds_states[ds]
    st.session_state.transactions = state["transactions"]
    st.session_state.iteration = state["iteration"]
    st.session_state.history = state["history"]
    st.session_state.last_rules = state["last_rules"]
    st.session_state.iteration_metrics = state["iteration_metrics"]
    st.session_state.min_support = state["min_support"]
    st.session_state.min_confidence = state["min_confidence"]
    st.session_state.auto_tune = state["auto_tune"]

# Initial sync
if "transactions" not in st.session_state:
    sync_ds_state()

# ═══════════════════════════════════════════════════════════════════════
# ALL AVAILABLE DOTA 2 ITEMS
# ═══════════════════════════════════════════════════════════════════════

ALL_ITEMS = [
    "Black King Bar", "Daedalus", "Butterfly", "Satanic", "Eye of Skadi",
    "Manta Style", "Monkey King Bar", "Desolator", "Diffusal Blade",
    "Silver Edge", "Maelstrom", "Mjollnir", "Radiance", "Bloodthorn",
    "Gleipnir", "Nullifier", "Heaven's Halberd", "Linken's Sphere",
    "Aghanim's Scepter", "Octarine Core", "Refresher Orb", "Scythe of Vyse",
    "Kaya", "Rod of Atos", "Witch Blade", "Meteor Hammer",
    "Blink Dagger", "Hurricane Pike", "Echo Sabre",
    "Shiva's Guard", "Assault Cuirass", "Heart of Tarrasque",
    "Vanguard", "Hood of Defiance", "Aeon Disk", "Crimson Guard",
    "Pipe of Insight", "Helm of the Dominator", "Sange", "Yasha",
    "Mekansm", "Guardian Greaves", "Lotus Orb", "Glimmer Cape",
    "Solar Crest", "Spirit Vessel", "Holy Locket", "Boots of Bearing",
    "Power Treads", "Phase Boots", "Arcane Boots",
    "Boots of Travel", "Tranquil Boots", "Force Staff",
    "Overwhelming Blink", "Swift Blink", "Arcane Blink",
    "Smoke of Deceit", "Dust of Appearance", "Gem of True Sight"
]


# ═══════════════════════════════════════════════════════════════════════
# HERO BANNER
# ═══════════════════════════════════════════════════════════════════════

st.markdown("""
<div class="hero-banner">
    <h1>DOTA 2 META ANALYZER</h1>
    <p>Self-Learning Market Basket Analysis Engine &nbsp;&bull;&nbsp; FP-Growth Mining &nbsp;&bull;&nbsp; Real-Time Recommendations</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## Dataset Selection")

    dataset_choice = st.radio(
        "Choose dataset to analyze:",
        ["Dataset A", "Dataset B", "Combined (A+B)"],
        index=["Dataset A", "Dataset B", "Combined (A+B)"].index(st.session_state.dataset_choice),
        help="Switch between datasets to compare item meta patterns."
    )

    if dataset_choice != st.session_state.dataset_choice:
        # Save current state before switching
        old_ds = st.session_state.dataset_choice
        st.session_state.ds_states[old_ds] = {
            "transactions": st.session_state.transactions,
            "iteration": st.session_state.iteration,
            "history": st.session_state.history,
            "last_rules": st.session_state.last_rules,
            "iteration_metrics": st.session_state.iteration_metrics,
            "min_support": st.session_state.min_support,
            "min_confidence": st.session_state.min_confidence,
            "auto_tune": st.session_state.auto_tune
        }
        # Switch and Load
        st.session_state.dataset_choice = dataset_choice
        sync_ds_state()
        st.rerun()

    stats = get_dataset_stats(st.session_state.transactions)
    st.markdown(f"""
    <div style="padding:8px;background:#2a475e;border-radius:2px;border:1px solid #3d6c8e;margin:8px 0;">
        <span class="stat-badge gold">{stats['count']} txns</span>
        <span class="stat-badge purple">{stats['unique_items']} items</span>
        <span class="stat-badge green">avg {stats['avg_size']}</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # ── ADD NEW TRANSACTION ──
    st.markdown("## Add Match Data")
    st.markdown("Simulate a new match by selecting items a hero built.")

    selected_items = st.multiselect(
        "Select items (4-7):",
        options=sorted(ALL_ITEMS),
        max_selections=7
    )

    role = st.selectbox("Hero Role:", ["carry", "mid", "offlane", "support"])

    add_clicked = st.button("ADD TRANSACTION & RE-LEARN", type="primary", use_container_width=True)

    if add_clicked:
        if len(selected_items) < 4:
            st.error("Please select at least 4 items.")
        else:
            st.session_state.transactions.append(selected_items)
            st.session_state.iteration += 1

            st.session_state.history.append({
                "iteration": st.session_state.iteration,
                "new_transaction": selected_items,
                "role": role,
                "total_transactions": len(st.session_state.transactions),
                "timestamp": datetime.now().strftime("%H:%M:%S")
            })

            st.success(f"Added! Total: {len(st.session_state.transactions)}")
            st.info(f"Re-learning... (Iteration {st.session_state.iteration})")

    st.markdown("---")
    st.markdown("**Batch Mode**")
    num_random = st.slider("Random transactions:", 10, 200, 50)

    if st.button("ADD RANDOM BATCH & RE-LEARN", use_container_width=True):
        CARRY = ["Black King Bar", "Daedalus", "Butterfly", "Satanic", "Manta Style",
                 "Monkey King Bar", "Desolator", "Eye of Skadi", "Mjollnir", "Radiance"]
        SUPPORT = ["Mekansm", "Guardian Greaves", "Lotus Orb", "Glimmer Cape",
                   "Solar Crest", "Pipe of Insight", "Spirit Vessel", "Boots of Bearing"]
        BOOTS = ["Power Treads", "Phase Boots", "Arcane Boots", "Boots of Travel", "Tranquil Boots"]

        for _ in range(num_random):
            pool = random.choice([CARRY, SUPPORT])
            boot = random.choice(BOOTS)
            picks = random.sample(pool, random.randint(3, 5))
            txn = list(set([boot] + picks))
            st.session_state.transactions.append(txn)

        st.session_state.iteration += 1
        st.session_state.history.append({
            "iteration": st.session_state.iteration,
            "new_transaction": f"{num_random} random transactions",
            "role": "mixed",
            "total_transactions": len(st.session_state.transactions),
            "timestamp": datetime.now().strftime("%H:%M:%S")
        })
        st.success(f"Added {num_random}! Total: {len(st.session_state.transactions)}")

    st.markdown("---")

    # ── SETTINGS ──
    st.markdown("## Mining Settings")

    auto_tune_toggle = st.toggle("Auto-Tune Thresholds", value=st.session_state.auto_tune,
                                  help="Let the system choose optimal min_support & min_confidence")
    st.session_state.auto_tune = auto_tune_toggle

    if not auto_tune_toggle:
        min_support = st.slider("Min Support", 0.01, 0.20, st.session_state.min_support, 0.01, key="min_support_slider")
        min_confidence = st.slider("Min Confidence", 0.1, 1.0, st.session_state.min_confidence, 0.05, key="min_confidence_slider")
        st.session_state.min_support = min_support
        st.session_state.min_confidence = min_confidence
    else:
        min_support = None
        min_confidence = None

    st.markdown("---")
    def reset_dataset_action():
        if st.session_state.dataset_choice == "Dataset B":
            st.session_state.transactions = load_base_data("data/dataset_B.csv")
        elif st.session_state.dataset_choice == "Combined (A+B)":
            a = load_base_data("data/dataset_A.csv")
            b = load_base_data("data/dataset_B.csv")
            st.session_state.transactions = a + b
        else:
            st.session_state.transactions = load_base_data("data/dataset_A.csv")
        st.session_state.iteration = 1
        st.session_state.history = []
        st.session_state.last_rules = None
        st.session_state.iteration_metrics = []
        st.session_state.min_support = 0.01
        st.session_state.min_confidence = 0.05
        # Set widget keys in callback before they render to force UI sync
        st.session_state.min_support_slider = 0.01
        st.session_state.min_confidence_slider = 0.05

    if st.button("RESET TO ORIGINAL DATASET", use_container_width=True, on_click=reset_dataset_action):
        st.success("Reset complete!")

    if st.button("🧹 PURGE TEST MODELS", use_container_width=True, help="Deletes all saved models except for the original v1-v3 versions."):
        import glob
        model_paths = glob.glob("models/model_v*.json")
        deleted_count = 0
        for p in model_paths:
            # Extract number from filename
            try:
                filename = os.path.basename(p)
                num_str = filename.replace("model_v", "").replace(".json", "")
                if num_str.isdigit() and int(num_str) > 3:
                    os.remove(p)
                    deleted_count += 1
            except Exception:
                continue
        
        # Reset counters
        for ds in st.session_state.ds_states.keys():
            if st.session_state.ds_states[ds]["iteration"] > 3:
                st.session_state.ds_states[ds]["iteration"] = 3
        
        st.session_state.iteration = 3
        if "inspected_model" in st.session_state:
            del st.session_state.inspected_model
        
        st.success(f"Purge complete! Deleted {deleted_count} test versions. Iteration reset to 3.")
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════
# AUTO-TUNE OR MANUAL THRESHOLDS
# ═══════════════════════════════════════════════════════════════════════

auto_tune_reason = ""
auto_tune_log = []

if st.session_state.auto_tune:
    with st.spinner("Auto-tuning thresholds..."):
        min_support, min_confidence, auto_tune_log, auto_tune_reason = auto_tune_thresholds(
            st.session_state.transactions
        )

# ═══════════════════════════════════════════════════════════════════════
# MAIN METRICS BAR
# ═══════════════════════════════════════════════════════════════════════

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("TRANSACTIONS", f"{len(st.session_state.transactions):,}")
col2.metric("ITERATION", st.session_state.iteration)
col3.metric("UNIQUE ITEMS", len(set(i for t in st.session_state.transactions for i in t)))
col4.metric("MIN SUPPORT", f"{min_support:.2f}")
col5.metric("MIN CONFIDENCE", f"{min_confidence:.0%}")

if st.session_state.auto_tune and auto_tune_reason:
    st.info(f"**Auto-Tune:** {auto_tune_reason}")

st.markdown("---")


# ═══════════════════════════════════════════════════════════════════════
# RUN MINING
# ═══════════════════════════════════════════════════════════════════════

fi, rules = run_mining(
    st.session_state.transactions,
    min_support=min_support,
    min_confidence=min_confidence
)

if fi is None:
    st.warning("Not enough data yet. Add more transactions to start mining.")
    st.stop()

if rules is None:
    st.warning("No rules found. Try lowering thresholds in the sidebar or enabling Auto-Tune.")
    st.stop()

# Track iteration metrics
if st.session_state.iteration > 0:
    current_metrics = {
        "iteration": st.session_state.iteration,
        "n_rules": len(rules),
        "avg_lift": round(rules["lift"].mean(), 4),
        "avg_confidence": round(rules["confidence"].mean(), 4),
        "avg_score": round(rules["score"].mean(), 4),
        "n_transactions": len(st.session_state.transactions)
    }
    if not st.session_state.iteration_metrics or \
       st.session_state.iteration_metrics[-1]["iteration"] != st.session_state.iteration:
        st.session_state.iteration_metrics.append(current_metrics)

# Detect drift
drift_results = detect_drift(st.session_state.last_rules, rules)
st.session_state.last_rules = rules.copy()

# Auto-save model version
save_model_version(rules, fi, st.session_state.iteration, st.session_state.dataset_choice)


# ═══════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "HOMEPAGE",
    "CART",
    "BUNDLES",
    "PROMOS",
    "INSIGHTS",
    "COMPARE",
    "STABILITY",
    "LEARNING LOG"
])


# ═══════════════════════════════════════════════════════════════════════
# TAB 1: HOMEPAGE RANKING
# ═══════════════════════════════════════════════════════════════════════

with tab1:
    st.subheader("Homepage Item Ranking")
    st.markdown("Items ranked by popularity in the current meta — displayed first to players entering the shop.")

    fi_copy = fi.copy()
    fi_copy["length"] = fi_copy["itemsets"].apply(len)
    singles = fi_copy[fi_copy["length"] == 1].copy()
    singles["item"] = singles["itemsets"].apply(lambda x: list(x)[0])
    top_singles = singles.sort_values("support", ascending=False).head(15)

    st.markdown("#### Top 15 Most Popular Items")

    for rank, (_, row) in enumerate(top_singles.iterrows(), 1):
        col_a, col_b, col_c = st.columns([1, 5, 2])
        col_a.markdown(f"**#{rank}**")
        col_b.markdown(f"**{row['item']}**")
        col_b.progress(row["support"] / top_singles["support"].iloc[0])
        col_c.markdown(f"<span class='stat-badge gold'>{row['support']:.2%}</span>", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("*Homepage ranking uses item frequency (support) from FP-Growth frequent itemsets.*")


# ═══════════════════════════════════════════════════════════════════════
# TAB 2: CART RECOMMENDATIONS
# ═══════════════════════════════════════════════════════════════════════

with tab2:
    st.subheader("Cart Cross-Sell Recommendations")
    st.markdown("Select an item a player already owns, and the system suggests powerful companion items.")

    all_items_in_rules = sorted(set(
        i for ant in rules["antecedents"] for i in ant
    ))

    if all_items_in_rules:
        selected_cart_item = st.selectbox("Select item in player's inventory:", all_items_in_rules)

        mask = rules["antecedents"].apply(lambda x: selected_cart_item in x)
        cart_recs = rules[mask].sort_values("score", ascending=False).head(8)

        if len(cart_recs) == 0:
            st.info(f"No recommendations for **{selected_cart_item}** at current thresholds.")
        else:
            st.markdown(f"#### If player has **{selected_cart_item}**, suggest:")

            for rank, (_, row) in enumerate(cart_recs.iterrows(), 1):
                rec_items = ", ".join(sorted(list(row["consequents"])))
                conf = row["confidence"]
                lift = row["lift"]
                score = row["score"]
                leverage = row.get("leverage", 0)
                conviction = row.get("conviction", 0)
                conv_display = f"{conviction:.2f}" if conviction != np.inf else "INF"

                with st.expander(f"#{rank} -> {rec_items}  |  Score: {score:.3f}  |  Confidence: {conf:.0%}"):
                    m1, m2, m3, m4, m5 = st.columns(5)
                    m1.metric("Support", f"{row['support']:.3f}")
                    m2.metric("Confidence", f"{conf:.2%}")
                    m3.metric("Lift", f"{lift:.2f}x")
                    m4.metric("Leverage", f"{leverage:.4f}")
                    m5.metric("Conviction", conv_display)

                    st.markdown(f"**Interpretation:** {conf:.0%} of players who buy **{selected_cart_item}** also buy **{rec_items}**. "
                               f"This combo is **{lift:.1f}x** more likely than random chance.")
    else:
        st.info("No rules available yet. Add more transactions.")


# ═══════════════════════════════════════════════════════════════════════
# TAB 3: FREQUENT BUNDLES
# ═══════════════════════════════════════════════════════════════════════

with tab3:
    st.subheader("Frequently Bought Together")
    st.markdown("Item combinations that frequently appear in the same hero build.")

    fi_copy2 = fi.copy()
    fi_copy2["length"] = fi_copy2["itemsets"].apply(len)
    bundles = fi_copy2[fi_copy2["length"] >= 2].sort_values("support", ascending=False)

    if len(bundles) == 0:
        st.info("No bundles found. Try lowering Min Support.")
    else:
        bundles_display = bundles.copy()
        bundles_display["Items"] = bundles_display["itemsets"].apply(lambda x: " + ".join(sorted(list(x))))
        bundles_display["Support %"] = (bundles_display["support"] * 100).round(2)
        bundles_display["Bundle Size"] = bundles_display["length"]

        st.markdown(f"#### Top {min(10, len(bundles_display))} Bundles")

        for i, (_, row) in enumerate(bundles_display.head(10).iterrows(), 1):
            items_list = sorted(list(row["itemsets"]))
            items_str = " + ".join(items_list)
            st.markdown(f"**{i}.** `{items_str}` — **{row['Support %']}%** of matches ({row['Bundle Size']} items)")

        st.markdown("---")
        st.markdown("#### Full Bundle Table")
        st.dataframe(
            bundles_display[["Items", "Support %", "Bundle Size"]].reset_index(drop=True),
            use_container_width=True, height=400
        )


# ═══════════════════════════════════════════════════════════════════════
# TAB 4: PROMO GENERATOR
# ═══════════════════════════════════════════════════════════════════════

with tab4:
    st.subheader("Promo Bundle Generator")
    st.markdown("AI-generated promotional combos based on association strength — for patch notes & item shop features.")

    top_promos = rules.head(10)

    for i, (_, row) in enumerate(top_promos.iterrows(), 1):
        ant = sorted(list(row["antecedents"]))
        cons = sorted(list(row["consequents"]))
        lift = row["lift"]
        conf = row["confidence"]
        support = row["support"]
        leverage = row.get("leverage", 0)
        conviction = row.get("conviction", 0)
        conv_display = f"{conviction:.2f}" if conviction != np.inf else "INF"

        if lift >= 2.0:
            badge = "STRONG BUNDLE"
            suggestion = "Feature as **'Recommended Combo'** with 10% shop discount"
        elif lift >= 1.5:
            badge = "GOOD PAIRING"
            suggestion = "Highlight in **'Players Also Buy'** section"
        else:
            badge = "SOFT SUGGESTION"
            suggestion = "Show as subtle recommendation on item tooltip"

        with st.expander(f"Deal #{i} — {badge}"):
            st.markdown(f"**Buy Together:** `{' + '.join(ant)}` -> `{' + '.join(cons)}`")

            p1, p2, p3, p4, p5 = st.columns(5)
            p1.metric("Support", f"{support:.3f}")
            p2.metric("Confidence", f"{conf:.2%}")
            p3.metric("Lift", f"{lift:.2f}x")
            p4.metric("Leverage", f"{leverage:.4f}")
            p5.metric("Conviction", conv_display)

            st.markdown(f"**Recommendation:** {suggestion}")


# ═══════════════════════════════════════════════════════════════════════
# TAB 5: BUSINESS INSIGHTS
# ═══════════════════════════════════════════════════════════════════════

with tab5:
    st.subheader("Business Insights Report")

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("#### Rule Quality Metrics")
        st.metric("Total Rules Discovered", len(rules))
        st.metric("Average Lift", f"{rules['lift'].mean():.4f}")
        st.metric("Average Confidence", f"{rules['confidence'].mean():.2%}")
        st.metric("Average Score", f"{rules['score'].mean():.4f}")
        if "leverage" in rules.columns:
            st.metric("Average Leverage", f"{rules['leverage'].mean():.4f}")

    with col_right:
        st.markdown("#### Top Findings")
        fi_ins = fi.copy()
        fi_ins["length"] = fi_ins["itemsets"].apply(len)

        top_item_row = fi_ins[fi_ins["length"] == 1].sort_values("support", ascending=False).iloc[0]
        top_item_name = list(top_item_row["itemsets"])[0]

        bundles_ins = fi_ins[fi_ins["length"] >= 2]
        if len(bundles_ins) > 0:
            top_bundle_row = bundles_ins.sort_values("support", ascending=False).iloc[0]
            top_bundle_items = ", ".join(sorted(list(top_bundle_row["itemsets"])))
            st.info(f"**Top bundle:** {top_bundle_items} ({top_bundle_row['support']:.2%})")

        best_rule = rules.iloc[0]
        st.info(f"**Most popular:** {top_item_name} ({top_item_row['support']:.2%} of matches)")
        st.info(f"**Strongest rule:** {sorted(list(best_rule['antecedents']))} -> {sorted(list(best_rule['consequents']))} (score: {best_rule['score']:.3f})")

    st.markdown("---")
    st.markdown("#### Drift Alerts (vs Previous Iteration)")
    if len(drift_results) == 0:
        st.success("No significant drift detected from last iteration.")
    else:
        drift_df = pd.DataFrame(drift_results)
        st.warning(f"{len(drift_results)} rule(s) shifted significantly!")
        st.dataframe(drift_df, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Meta Balance Assessment")
    avg_lift = rules['lift'].mean()
    if avg_lift > 2.0:
        st.error("**Very strong item synergies detected.** Balance team should review dominant combos — some items are being purchased together far more than expected.")
    elif avg_lift > 1.5:
        st.warning("**Moderate item synergies.** Some combos may need attention in the next balance patch.")
    else:
        st.success("**Item diversity is healthy.** The meta appears well-balanced with no extreme item dependencies.")

    # Auto-tune log
    if st.session_state.auto_tune and auto_tune_log:
        st.markdown("---")
        st.markdown("#### Auto-Tune Search Log")
        tune_df = pd.DataFrame(auto_tune_log)
        st.dataframe(tune_df.sort_values("score", ascending=False).head(15), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════
# TAB 6: DATASET COMPARISON
# ═══════════════════════════════════════════════════════════════════════

with tab6:
    st.subheader("Deep Patch Comparison: Patch 1.0 vs Patch 1.1")
    st.markdown("Detailed breakdown of how item builds and hero builds shifted across balance patches.")

    # 🔄 Sync current state to ds_states before comparing to ensure live updates
    if st.session_state.dataset_choice in st.session_state.ds_states:
        st.session_state.ds_states[st.session_state.dataset_choice]["transactions"] = st.session_state.transactions

    data_a = st.session_state.ds_states["Dataset A"]["transactions"]
    data_b = st.session_state.ds_states["Dataset B"]["transactions"]
    stats_a = get_dataset_stats(data_a)
    stats_b = get_dataset_stats(data_b)

    # 1. MACRO STATS COMPARISON
    m1, m2, m3 = st.columns(3)
    m1.metric("Matches Analyzed", stats_b["count"], delta=stats_b["count"] - stats_a["count"])
    m2.metric("Unique Items Used", stats_b["unique_items"], delta=stats_b["unique_items"] - stats_a["unique_items"])
    m3.metric("Avg Items per Hero", stats_b["avg_size"], delta=round(stats_b["avg_size"] - stats_a["avg_size"], 2))

    st.markdown("---")
    
    # 2. RULE META SHIFT
    st.markdown("#### 🔄 Meta Shift: Build Evolution")
    
    # Run mining for both with consistent thresholds
    with st.spinner("Analyzing both patches..."):
        fi_a, rules_a = run_mining(data_a, min_support=0.04, min_confidence=0.3)
        fi_b, rules_b = run_mining(data_b, min_support=0.04, min_confidence=0.3)

    if rules_a is not None and rules_b is not None:
        def get_sets(df):
            return {(frozenset(r["antecedents"]), frozenset(r["consequents"])): r["lift"] for _, r in df.iterrows()}
        
        sets_a = get_sets(rules_a)
        sets_b = get_sets(rules_b)
        
        all_rules = set(sets_a.keys()).union(set(sets_b.keys()))
        lost_rules = set(sets_a.keys()) - set(sets_b.keys())
        new_rules = set(sets_b.keys()) - set(sets_a.keys())
        common_rules = set(sets_a.keys()).intersection(set(sets_b.keys()))

        c1, c2, c3 = st.columns(3)
        c1.metric("New Builds Found", len(new_rules))
        c2.metric("Obsolete Builds", len(lost_rules), delta=-len(lost_rules), delta_color="inverse")
        c3.metric("Stable Core Builds", len(common_rules))

        col_new, col_lost = st.columns(2)
        
        with col_new:
            st.markdown("##### ✨ Emerging Meta (B Only)")
            if new_rules:
                for r in list(new_rules)[:8]:
                    st.markdown(f"**NEW**: `{' + '.join(sorted(list(r[0])))}` → `{' + '.join(sorted(list(r[1])))}`")
            else:
                st.info("No new builds detected.")

        with col_lost:
            st.markdown("##### ❌ Lost Meta (A Only)")
            if lost_rules:
                for r in list(lost_rules)[:8]:
                    st.markdown(f"**LOST**: `{' + '.join(sorted(list(r[0])))}` → `{' + '.join(sorted(list(r[1])))}`")
            else:
                st.info("All builds from patch 1.0 remain viable.")

    st.markdown("---")
    
    # 3. ITEM POPULARITY SHIFTS
    st.markdown("#### 📈 Item Popularity Delta (A ➔ B)")
    
    if fi_a is not None and fi_b is not None:
        def get_single_counts(fi):
            s = fi[fi["itemsets"].apply(len) == 1].copy()
            s["item"] = s["itemsets"].apply(lambda x: list(x)[0])
            return s.set_index("item")["support"]
        
        sup_a = get_single_counts(fi_a)
        sup_b = get_single_counts(fi_b)
        
        item_comp = pd.DataFrame({"Patch 1.0": sup_a, "Patch 1.1": sup_b}).fillna(0)
        item_comp["Delta"] = item_comp["Patch 1.1"] - item_comp["Patch 1.0"]
        item_comp = item_comp.sort_values("Delta", ascending=False)

        col_win, col_loss = st.columns(2)
        
        with col_win:
            st.markdown("**Biggest Winners (Buffed?)**")
            winners = item_comp[item_comp["Delta"] > 0].head(5)
            for item, row in winners.iterrows():
                st.metric(item, f"{row['Patch 1.1']:.1%}", delta=f"{row['Delta']:.1%}")

        with col_loss:
            st.markdown("**Biggest Losers (Nerfed?)**")
            losers = item_comp[item_comp["Delta"] < 0].tail(5).iloc[::-1] # Reverse for biggest losers first
            for item, row in losers.iterrows():
                st.metric(item, f"{row['Patch 1.1']:.1%}", delta=f"{row['Delta']:.1%}", delta_color="inverse")

    if fi_a is not None and fi_b is not None:
        fi_a_s = fi_a[fi_a["itemsets"].apply(len) == 1].copy()
        fi_a_s["item"] = fi_a_s["itemsets"].apply(lambda x: list(x)[0])
        fi_a_s = fi_a_s.rename(columns={"support": "support_A"})

        fi_b_s = fi_b[fi_b["itemsets"].apply(len) == 1].copy()
        fi_b_s["item"] = fi_b_s["itemsets"].apply(lambda x: list(x)[0])
        fi_b_s = fi_b_s.rename(columns={"support": "support_B"})

        comparison = fi_a_s[["item", "support_A"]].merge(fi_b_s[["item", "support_B"]], on="item", how="outer").fillna(0)
        comparison["change"] = comparison["support_B"] - comparison["support_A"]
        comparison["change_pct"] = (comparison["change"] * 100).round(2)
        comparison = comparison.sort_values("change", ascending=False)

        st.markdown("**Rising Items (B > A):**")
        rising = comparison[comparison["change"] > 0.01].head(5)
        for _, r in rising.iterrows():
            st.markdown(f"**{r['item']}**: {r['support_A']:.2%} -> {r['support_B']:.2%} (+{r['change_pct']}%)")

        st.markdown("**Falling Items (A > B):**")
        falling = comparison[comparison["change"] < -0.01].tail(5)
        for _, r in falling.iterrows():
            st.markdown(f"**{r['item']}**: {r['support_A']:.2%} -> {r['support_B']:.2%} ({r['change_pct']}%)")


# ═══════════════════════════════════════════════════════════════════════
# TAB 7: RULE STABILITY
# ═══════════════════════════════════════════════════════════════════════

with tab7:
    st.subheader("Rule Stability Analysis")
    st.markdown("Bootstrap validation: are the top rules **reliable** or just noise? "
                "The system subsamples 80% of data multiple times and checks if the same rules survive.")

    if st.button("RUN STABILITY TEST", type="primary", use_container_width=True):
        with st.spinner("Running bootstrap stability test (5 iterations)..."):
            stability_score, stability_details, stability_msg = test_rule_stability(
                st.session_state.transactions, rules,
                n_bootstrap=5, sample_frac=0.8,
                min_sup=min_support, min_conf=min_confidence
            )

        # Score display
        score_pct = int(stability_score * 100)
        if score_pct >= 80:
            st.success(f"**Stability Score: {score_pct}%** — Rules are highly stable!")
        elif score_pct >= 50:
            st.warning(f"**Stability Score: {score_pct}%** — Moderate stability, some rules may be noisy.")
        else:
            st.error(f"**Stability Score: {score_pct}%** — Rules are unstable. Consider more data or different thresholds.")

        st.info(stability_msg)

        if stability_details:
            st.markdown("#### Rule Survival Details")
            st.dataframe(pd.DataFrame(stability_details), use_container_width=True)
    else:
        st.markdown("""
        Click the button above to run a bootstrap stability test on the current top-10 rules.

        **How it works:**
        1. Randomly sample 80% of transactions (5 times)
        2. Re-mine rules on each subsample
        3. Check how many of the original top-10 rules appear in majority of subsamples
        4. Rules that survive are considered **stable** and reliable for business decisions

        > *This is a form of cross-validation adapted for unsupervised pattern mining.*
        """)


# ═══════════════════════════════════════════════════════════════════════
# TAB 8: SELF-LEARNING LOG
# ═══════════════════════════════════════════════════════════════════════

with tab8:
    st.subheader("Self-Learning Iteration Log")
    st.markdown("Every time new data is added, the system re-learns patterns and updates all recommendations automatically.")

    if len(st.session_state.iteration_metrics) > 1:
        st.markdown("#### Learning Curve")
        metrics_df = pd.DataFrame(st.session_state.iteration_metrics)

        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("**Rules Discovered Over Iterations**")
            st.line_chart(metrics_df.set_index("iteration")["n_rules"], use_container_width=True)

        with chart_col2:
            st.markdown("**Average Lift Over Iterations**")
            st.line_chart(metrics_df.set_index("iteration")["avg_lift"], use_container_width=True)

        st.markdown("#### Metrics Table")
        st.dataframe(metrics_df, use_container_width=True)

    st.markdown("---")
    st.markdown("#### Transaction History")

    if len(st.session_state.history) == 0:
        st.info("No iterations logged yet. Add a transaction from the sidebar to start the learning loop.")
    else:
        for entry in reversed(st.session_state.history):
            ts = entry.get("timestamp", "")
            with st.expander(f"Iteration {entry['iteration']} — {ts} — Role: {entry['role']} | Total: {entry['total_transactions']}"):
                if isinstance(entry["new_transaction"], list):
                    items_str = ", ".join(entry["new_transaction"])
                    st.markdown(f"**Items added:** `{items_str}`")
                else:
                    st.markdown(f"**Action:** {entry['new_transaction']}")

    # Model versions
    st.markdown("---")
    # ── INTERACTIVE MODEL INSPECTOR ──
    st.markdown("---")
    st.markdown("#### Interactive Model Inspector")
    st.markdown("Select a saved model version to audit its rules and compare against the current meta.")

    model_files = sorted([f for f in os.listdir("models") if f.endswith(".json")], reverse=True) if os.path.exists("models") else []
    
    if model_files:
        col_sel, col_btn = st.columns([3, 1])
        selected_model_file = col_sel.selectbox("Select Model Version:", model_files, label_visibility="collapsed")
        inspect_clicked = col_btn.button("INSPECT VERSION", use_container_width=True)

        if inspect_clicked or "inspected_model" in st.session_state:
            if inspect_clicked:
                filepath = os.path.join("models", selected_model_file)
                try:
                    with open(filepath, "r") as f:
                        st.session_state.inspected_model = json.load(f)
                        st.session_state.inspected_model_name = selected_model_file
                except Exception as e:
                    st.error(f"Error loading model: {e}")

            if "inspected_model" in st.session_state:
                model = st.session_state.inspected_model
                
                # 1. Separate Metadata and Rules (Robust Handling)
                if isinstance(model, dict) and "rules" in model:
                    # New Format
                    inspect_df = pd.DataFrame(model["rules"])
                    meta = model.get("_meta", {})
                else:
                    # Legacy Format (list of records or dict-orient dict)
                    meta = model.get("_meta", {})
                    # If it's a dict where keys are columns
                    rules_only = {k: v for k, v in model.items() if k != "_meta"}
                    inspect_df = pd.DataFrame(rules_only)

                # Filter out rows that are not actually rules (e.g. from mixed dict alignment)
                if not inspect_df.empty and "antecedents" in inspect_df.columns:
                    inspect_df = inspect_df.dropna(subset=["antecedents", "consequents"])
                
                st.markdown(f"##### Audit: {st.session_state.inspected_model_name}")
                
                # Metadata metrics
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Iteration", meta.get("iteration", "?"))
                m2.metric("Dataset", meta.get("dataset", "?"))
                m3.metric("Rules", meta.get("n_rules", "?"))
                m4.metric("Transactions", meta.get("total_transactions", "?"))

                # Rules Table
                st.markdown("**Rules in this Version:**")
                
                # Format for display
                display_df = inspect_df.copy()
                if "antecedents" in display_df.columns:
                    display_df["antecedents"] = display_df["antecedents"].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)
                    display_df["consequents"] = display_df["consequents"].apply(lambda x: ", ".join(x) if isinstance(x, list) else x)
                
                st.dataframe(display_df, use_container_width=True, height=300)

                # Meta Comparison logic
                st.markdown("---")
                st.markdown("#### Meta Shift Audit")
                
                # Current vs Inspected
                current_rules_sets = set()
                if rules is not None:
                    for _, r in rules.iterrows():
                        if isinstance(r["antecedents"], (list, set, frozenset)) and isinstance(r["consequents"], (list, set, frozenset)):
                            current_rules_sets.add((frozenset(r["antecedents"]), frozenset(r["consequents"])))
                
                inspected_rules_sets = set()
                if not inspect_df.empty and "antecedents" in inspect_df.columns:
                    for _, r in inspect_df.iterrows():
                        # Safe conversion to frozenset
                        ant = r["antecedents"]
                        cons = r["consequents"]
                        if isinstance(ant, list) and isinstance(cons, list):
                            inspected_rules_sets.add((frozenset(ant), frozenset(cons)))
                
                survived = inspected_rules_sets.intersection(current_rules_sets)
                lost = inspected_rules_sets - current_rules_sets
                new = current_rules_sets - inspected_rules_sets

                c1, c2, c3 = st.columns(3)
                c1.metric("Rules Survived", len(survived))
                c2.metric("Rules Lost", len(lost), delta=len(lost), delta_color="inverse")
                c3.metric("New Rules in Meta", len(new), delta=len(new))

                if lost:
                    with st.expander("View Lost Rules (Builds that fell out of favor)"):
                        sorted_lost = sorted(list(lost))
                        for r in sorted_lost[:10]:
                            st.markdown(f"**LOST**: `{' + '.join(sorted(list(r[0])))}` → `{' + '.join(sorted(list(r[1])))}`")
                
                if new:
                    with st.expander("View New Rules (Emerging Meta Builds)"):
                        sorted_new = sorted(list(new))
                        for r in sorted_new[:10]:
                            st.markdown(f"**NEW**: `{' + '.join(sorted(list(r[0])))}` → `{' + '.join(sorted(list(r[1])))}`")
    else:
        st.info("No model versions saved yet. Add matches to trigger the self-learning loop.")
