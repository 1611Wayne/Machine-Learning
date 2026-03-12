# Pipeline Architecture Diagram

## System Pipeline

```mermaid
flowchart TD
    subgraph DATA["📂 Data Ingestion"]
        A1["Dataset A<br/>1,200 txns<br/>Patch 1.0"] --> LOAD
        A2["Dataset B<br/>1,200 txns<br/>Patch 1.1"] --> LOAD
        A3["User Input<br/>Manual / Random Batch"] --> LOAD
        LOAD["Data Loader<br/>CSV Parser + ast.literal_eval"]
    end

    subgraph CLEAN["🧹 Preprocessing"]
        LOAD --> VALIDATE["Validation<br/>Min 4 items per basket<br/>Deduplication"]
        VALIDATE --> ENCODE["Transaction Encoding<br/>mlxtend TransactionEncoder<br/>One-hot boolean matrix"]
    end

    subgraph MINE["⚙️ Mining Engine"]
        ENCODE --> AUTOTUNE{"Auto-Tune?"}
        AUTOTUNE -- "Yes" --> GRID["Grid Search<br/>7 support × 5 confidence<br/>Score: lift × rule_count × range_bonus"]
        AUTOTUNE -- "No" --> MANUAL["Manual Thresholds<br/>User-set minsup / minconf"]
        GRID --> FPGROWTH
        MANUAL --> FPGROWTH
        FPGROWTH["FP-Growth<br/>Frequent Itemsets<br/>No candidate generation"]
        FPGROWTH --> RULES["Association Rules<br/>support, confidence, lift<br/>leverage, conviction"]
    end

    subgraph SCORE["📊 Scoring & Evaluation"]
        RULES --> SCORING["Custom Scoring Model<br/>0.4×lift + 0.3×conf<br/>+ 0.2×sup + 0.1×conv"]
        SCORING --> STABILITY["Bootstrap Stability Test<br/>5 × 80% subsamples<br/>Survival rate of top-10"]
        SCORING --> DRIFT["Drift Detection<br/>Compare vs previous iteration<br/>Flag Δsupport > 0.05"]
    end

    subgraph STORE["💾 Storage & Versioning"]
        SCORING --> SAVE["Model Version Save<br/>models/model_vN.json<br/>Top 20 rules + metadata"]
        SAVE --> HISTORY["Iteration History<br/>Session state log<br/>Metrics per iteration"]
    end

    subgraph OUTPUT["🎯 Recommendations"]
        SCORING --> REC1["🏠 Homepage Ranking<br/>Top items by support"]
        SCORING --> REC2["🛒 Cart Cross-Sell<br/>If item X → suggest Y"]
        SCORING --> REC3["📦 Frequent Bundles<br/>Multi-item combos"]
        SCORING --> REC4["🎁 Promo Generator<br/>Bundle deals by lift"]
        SCORING --> REC5["📊 Business Insights<br/>Meta balance report"]
        SCORING --> REC6["🔬 Dataset Comparison<br/>A vs B side-by-side"]
    end

    subgraph LOOP["🔄 Self-Learning Loop"]
        REC1 --> FEEDBACK["New Transaction Added"]
        FEEDBACK --> LOAD
        HISTORY --> CHART["Learning Curve Charts<br/>Rules/Lift over iterations"]
    end

    style DATA fill:#1a2332,stroke:#ed8936,color:#e2e8f0
    style CLEAN fill:#1a2332,stroke:#22c55e,color:#e2e8f0
    style MINE fill:#1a2332,stroke:#6366f1,color:#e2e8f0
    style SCORE fill:#1a2332,stroke:#f59e0b,color:#e2e8f0
    style STORE fill:#1a2332,stroke:#a855f7,color:#e2e8f0
    style OUTPUT fill:#1a2332,stroke:#ef4444,color:#e2e8f0
    style LOOP fill:#1a2332,stroke:#14b8a6,color:#e2e8f0
```

## Key Architecture Decisions

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Mining Engine | FP-Growth | Faster than Apriori for dense baskets, no candidate generation |
| Scoring | Multi-metric weighted | Single metrics (lift alone) miss nuances; combined score captures rule quality holistically |
| Stability | Bootstrap subsampling | Validates that rules are not artifacts of specific data subsets |
| Drift Detection | Support delta comparison | Simple, interpretable, catches meaningful meta shifts |
| Storage | JSON versioning | Lightweight, human-readable, easy to compare across iterations |
| UI Framework | Streamlit | Rapid prototyping, built-in session state for self-learning loop |

## Self-Learning Iteration Flow

```mermaid
sequenceDiagram
    participant User
    participant UI as Streamlit UI
    participant Engine as FP-Growth Engine
    participant Store as Model Storage

    User->>UI: Load Dataset A
    UI->>Engine: Mine patterns (Iteration 1)
    Engine->>Store: Save model_v1.json
    Engine->>UI: Display recommendations

    User->>UI: Add new transaction(s)
    UI->>Engine: Re-mine ALL data (Iteration 2)
    Engine->>Engine: Detect drift vs Iteration 1
    Engine->>Store: Save model_v2.json
    Engine->>UI: Updated recommendations + drift alerts

    User->>UI: Add more data / switch dataset
    UI->>Engine: Re-mine (Iteration 3)
    Engine->>Engine: Detect drift vs Iteration 2
    Engine->>Store: Save model_v3.json
    Engine->>UI: Updated recommendations + learning curve
```
