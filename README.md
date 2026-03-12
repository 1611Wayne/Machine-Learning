# ⚔️ Dota 2 Meta Analyzer — AI-Powered Self-Learning MBA System

A **Market Basket Analysis (MBA)** engine for Dota 2 item builds. The system ingests match transaction data, mines item patterns using **FP-Growth**, evaluates rules with a custom scoring model, and generates real-time business-ready recommendations — all through a premium Streamlit dashboard.

> **Business Context:** This system serves as an intelligent backend for a Dota 2 item shop recommender. It helps game designers, balance teams, and players understand the current item meta, discover optimal item combos, and detect meta shifts across game patches.

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.8+** installed and added to PATH

### Setup
```bash
# (Optional) Create a virtual environment
python -m venv venv
.\venv\Scripts\activate    # Windows
# source venv/bin/activate  # Mac/Linux

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

The app will open at `http://localhost:8501`.

---

## 📁 Project Structure

```
dmbi/
├── app.py                 # Main Streamlit application (all features)
├── requirements.txt       # Python dependencies
├── README.md              # This file
├── data/
│   ├── dataset_A.csv      # 1,200 transactions — Patch 1.0
│   └── dataset_B.csv      # 1,200 transactions — Patch 1.1
├── models/
│   ├── model_v1.json      # Saved model version 1
│   ├── model_v2.json      # Saved model version 2
│   └── model_v3.json      # Saved model version 3
├── docs/
│   └── pipeline_diagram.md # Pipeline architecture diagram
└── mba_project.ipynb      # Jupyter notebook (initial analysis)
```

---

## 📊 Datasets

| Dataset | Transactions | Unique Items | Avg Basket | Patch |
|---------|-------------|-------------|-----------|-------|
| Dataset A | 1,200 | 60+ | 5.1 items | 1.0 |
| Dataset B | 1,200 | 60+ | 5.3 items | 1.1 |

Both datasets are **synthetic**, designed to realistically simulate Dota 2 match item builds with role-based purchasing patterns (carry, mid, offlane, support).

---

## ⚙️ Mining Algorithm: FP-Growth

### Why FP-Growth over Apriori?

| Feature | Apriori | FP-Growth (Chosen) |
|---------|---------|-------------------|
| Database scans | Multiple passes | **2 passes** |
| Candidate generation | Generates all candidates | **No candidates** (uses FP-tree) |
| Memory usage | High for dense data | **Compressed** via tree structure |
| Speed | Slower for large itemsets | **Significantly faster** |
| Best for | Sparse, small datasets | **Dense baskets** (like Dota builds) |

FP-Growth is ideal for our use case because Dota 2 item builds are **dense** (4–7 items per match) with **moderate item diversity** (60+ items). The compressed FP-tree avoids Apriori's exponential candidate explosion.

---

## 🧠 Self-Learning Strategy

The system demonstrates **automated learning** beyond manual threshold input:

### Intelligent Mechanisms

1. **Auto-Threshold Tuning** — The AI searches a grid of support/confidence combos and selects the optimal one targeting 15–50 rules with high average lift.

2. **Rule Stability Testing** — Bootstrap validation (5 × 80% subsamples) checks which top rules survive across data subsets, filtering out noise.

3. **Drift Detection** — Compares rule support across iterations to detect rising/falling item meta trends.

4. **Custom Multi-Metric Scoring** — Rules are scored using: `0.4×lift + 0.3×confidence + 0.2×support + 0.1×conviction`

5. **Model Versioning** — Each re-learn auto-saves to `models/model_vN.json` for comparison.

### Learning Loop (3+ Iterations)
1. **Iteration 1:** Load base dataset → mine rules → generate recommendations
2. **Iteration 2:** Add new transactions → system re-mines → outputs update automatically
3. **Iteration 3:** Add more data → system adapts → drift alerts fire if meta shifts

---

## 📋 System Outputs

| Output | Description |
|--------|-------------|
| 🏠 Homepage Ranking | Top items by support — what players see first |
| 🛒 Cart Recommendations | Cross-sell suggestions with full metrics |
| 📦 Frequent Bundles | Multi-item combos that appear together |
| 🎁 Promo Generator | AI-generated bundle deals with strength badges |
| 📊 Business Insights | Rule quality, meta balance, drift alerts |
| 🔬 Dataset Comparison | Side-by-side A vs B analysis |
| 🧠 Rule Stability | Bootstrap validation of top rules |
| 🔄 Self-Learning Log | Iteration history with learning curve charts |

---

## 👥 Who Uses This?

- **Game Designers:** Understand the item meta and balance decisions
- **Players:** Get optimized item build recommendations
- **Admins/Analysts:** Monitor meta drift across patches
- **Balance Team:** Detect overpowered item synergies

---

## ⚠️ AI Assistance Disclosure

AI tools (including LLM-based assistants) were used to assist with code generation, documentation, and system design. All logic has been reviewed, understood, and can be justified by the team.

---

## 📝 Limitations & Future Improvements

### Limitations
- Synthetic data may not perfectly reflect real match diversity
- FP-Growth does not account for temporal ordering of item purchases
- Bootstrap stability test adds computational overhead

### Future Improvements
- Connect to live Dota 2 API for real-time match data
- Add hero-specific recommendations (e.g., "items for Anti-Mage")
- Implement ECLAT for comparison
- Add A/B testing simulation for promo bundles
- Deploy as a REST API with FastAPI for integration
