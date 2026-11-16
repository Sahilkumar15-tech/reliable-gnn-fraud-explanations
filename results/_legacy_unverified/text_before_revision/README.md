# Elliptic GNN Explainability — Capstone Project

> **Detecting Illicit Bitcoin Transactions with Graph Neural Networks and Explainability Analysis**

---

## 📋 Project Overview

This project investigates the **trade-off between predictive performance and post-hoc explanation reliability** in GNN-based fraud detection on the Elliptic Bitcoin dataset.

Three training conditions are evaluated:
- **C0** — Standard Binary Cross-Entropy
- **C1** — Class-Weighted BCE (to address 9.24:1 imbalance)
- **C2** — Focal Loss

Explanations are generated via **GNNExplainer** and **PGExplainer**, evaluated on Fidelity+, Fidelity−, Sparsity, and Stability.

---

## 📁 Directory Structure

```
elliptic_gnn_project_source/
├── configs/          # Centralized YAML config
├── data/
│   ├── raw/          # Elliptic CSV files (not tracked by git)
│   └── processed/    # PyG graph objects, splits
├── dashboard/        # 6-page Streamlit dashboard
├── explanations/     # Saved explanation cohorts & subgraphs
├── models/           # Trained model checkpoints
├── notebooks/        # EDA notebook
├── outputs/          # Logs, metrics, plots
├── paper/            # IEEE-format draft
├── src/              # Core Python modules
└── tests/            # Unit tests
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Place raw data
Copy the three Elliptic CSV files into `data/raw/` (see `data/raw/README.md`).

### 3. Run the Streamlit dashboard
```bash
streamlit run dashboard/app.py
```

### 4. Run unit tests
```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 🔑 Key Modules

| File | Purpose |
|------|---------|
| `src/data_loader.py` | Load and validate raw CSV files |
| `src/preprocessing.py` | Encode labels, temporal train/test split |
| `src/graph_builder.py` | Build PyG `Data` object, ego-network visualisation |
| `src/models.py` | GraphSAGE architecture + loss functions |
| `src/train.py` | Training loops with checkpointing |
| `src/evaluate.py` | Metrics: F1, MCC, AUC-ROC + statistical tests |
| `src/explain.py` | GNNExplainer / PGExplainer + reliability metrics |

---

## ⚠️ Temporal Split Constraint

The pipeline enforces **strict temporal separation**: time steps 1–34 are used for training, and 35–49 for testing. No information from future time steps is used during training.

---

## 📄 License

Academic use only — MCA Capstone Project.
