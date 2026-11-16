> WARNING: contains claims marked invalid in docs/claims_ledger.md. Do not submit or present until rewritten after verified experiments.

# Detailed Project Synopsis

## 1. Project Title

**Reliability of Post-Hoc Explanations in Imbalance-Corrected Graph Neural Network-Based Illicit Bitcoin Transaction Detection**

### Short title

**Reliable Explainable GNN Fraud Detection**

### Project type

Research-oriented machine learning system with a **Streamlit web application and analytical dashboard**.

---

## 2. Abstract

Financial fraud detection is a highly imbalanced classification problem because illicit transactions constitute only a small proportion of overall financial activity. Conventional machine learning models often process transactions independently and may fail to capture relationships between connected transactions. Graph Neural Networks—GNNs—can use both transaction attributes and graph relationships to identify suspicious activity. However, GNN predictions are difficult to interpret, particularly when class-imbalance correction methods alter the model’s learning behaviour.

This project investigates how different class-imbalance correction strategies affect both the predictive performance and the reliability of post-hoc explanations generated for a GNN-based illicit Bitcoin transaction detector. The Elliptic Bitcoin dataset is used as the experimental testbed. It contains 203,769 transaction nodes, 234,355 directed payment-flow edges and 49 temporal graph components. Of these transactions, 4,545 are labelled illicit, 42,019 are labelled licit and 157,205 are unlabelled.

A GraphSAGE model will be trained under three controlled conditions: ordinary binary cross-entropy loss, class-weighted binary cross-entropy and focal loss. Random Forest and a feature-based neural network will be implemented as non-graph baselines. GNNExplainer and PGExplainer will then generate feature- and edge-level explanations for a fixed sample of test transactions.

Explanation quality will be evaluated using fidelity, stability, reproducibility, consistency, sparsity and runtime. Predictive performance will be measured using PR-AUC, precision, recall, F1-score, Matthews correlation coefficient and confusion matrices. A strict temporal evaluation protocol will be followed to avoid information leakage.

The final application will provide a Streamlit dashboard for exploring the dataset, comparing trained models, viewing transaction neighbourhoods, comparing explanations and analysing the relationship between predictive performance and explanation reliability. The project aims to determine whether improvements in fraud detection necessarily produce more reliable explanations or whether a trade-off exists.

**Keywords:** Graph Neural Networks, fraud detection, Bitcoin, class imbalance, explainable AI, GNNExplainer, PGExplainer, GraphSAGE, focal loss, explanation reliability.

---

## 3. Introduction

Financial institutions process a large number of transactions, while only a small fraction may be connected to fraud, money laundering, ransomware, scams or other illicit activities. This creates a severe class-imbalance problem: a model can obtain high overall accuracy by predicting most transactions as legitimate while failing to identify the minority illicit class.

Financial transactions are also relational. One transaction may transfer funds to another transaction, and suspicious behaviour may become visible only when the surrounding network is analysed. Traditional tabular models such as Logistic Regression, Random Forest and basic neural networks generally process transactions independently. They may not fully utilise information contained in relationships between transactions.

Graph Neural Networks are designed to process graph-structured data. In a transaction graph, transactions can be represented as nodes, and payment flows can be represented as directed edges. A GNN learns a representation for each transaction by combining its attributes with information from neighbouring transactions.

Although GNNs may support relational fraud detection, their predictions are difficult to understand. Post-hoc explainability techniques such as GNNExplainer and PGExplainer can identify important features and graph connections that influence a particular prediction. However, an explanation is useful only if it is faithful to the trained model, stable under small changes and reproducible across repeated runs.

Class-imbalance correction changes the model’s learning objective. Methods such as weighted loss and focal loss cause the model to assign greater importance to minority illicit transactions. This may improve recall and F1-score, but it may also change the nodes, edges and features used by the GNN. Therefore, improved predictive performance does not automatically guarantee reliable explanations.

This project studies that relationship systematically.

---

## 4. Problem Statement

Fraud analysts and machine learning researchers cannot automatically assume that explanations generated by an imbalance-corrected GNN are reliable merely because the model achieves improved predictive performance.

Class-imbalance correction methods change the importance assigned to illicit and licit transactions during training. As a result, the model may rely on different features and graph relationships under different correction strategies. These changes may affect the fidelity, stability, sparsity and reproducibility of post-hoc explanations.

Existing studies commonly evaluate fraud-detection models using predictive measures such as accuracy, precision, recall, F1-score, PR-AUC and ROC-AUC. GNN explanation methods are often evaluated separately. The combined effect of imbalance correction on both GNN detection performance and explanation reliability—particularly under temporal evaluation using the Elliptic dataset—requires further controlled investigation.

Therefore, the problem addressed by this project is:

> **To determine how different class-imbalance correction strategies affect the predictive performance and post-hoc explanation reliability of a Graph Neural Network trained for illicit Bitcoin transaction detection.**

---

## 5. Motivation

The project is motivated by the following factors:

1. **Fraud is a minority-class problem.** Illicit transactions form only a small percentage of all transactions.
2. **Accuracy is misleading under class imbalance.** A model can achieve high accuracy while failing to detect fraud.
3. **Transactions have relational information.** The flow of funds between transactions can provide useful fraud signals.
4. **GNNs are difficult to interpret.** Their predictions depend on both numerical features and graph neighbourhoods.
5. **Explanation quality is separate from prediction quality.** A correct prediction may have an unstable or unfaithful explanation.
6. **Imbalance correction may alter explanations.** Increasing the importance of minority examples may change the model’s learned decision process.
7. **High-stakes systems require trustworthy reasoning.** Analysts should know whether explanations genuinely represent model behaviour.
8. **The topic is suitable for research publication.** The project combines graph machine learning, imbalanced learning, explainable AI, temporal evaluation and statistical analysis.

---

## 6. Aim of the Project

The main aim is:

> **To develop and evaluate an imbalance-aware, explainable GNN-based illicit Bitcoin transaction-detection system and determine whether predictive improvements are associated with improved or degraded explanation reliability.**

---

## 7. Objectives

### Primary objective
To systematically evaluate the reliability of post-hoc explanations generated by a GNN fraud detector under different class-imbalance correction strategies.

### Supporting objectives
1. Analyse the Elliptic Bitcoin dataset and its temporal class distribution.
2. Validate the transaction, label, feature and edge files.
3. Construct temporal transaction graphs suitable for GNN training.
4. Develop non-graph baseline models.
5. Develop a GraphSAGE illicit-transaction classifier.
6. Establish an uncorrected GNN baseline.
7. Implement class-weighted binary cross-entropy.
8. Implement focal loss.
9. Compare predictive performance across all training conditions.
10. Implement GNNExplainer.
11. Implement PGExplainer.
12. Generate explanations for a fixed sample of test transactions.
13. Measure fidelity, stability, reproducibility, consistency and sparsity.
14. Statistically compare explanation reliability across conditions.
15. Analyse the relationship between detection performance and explanation quality.
16. Develop a Streamlit application for visual exploration and model comparison.
17. Document the methodology and results in IEEE paper format.
18. Make the experiment reproducible through fixed seeds, saved configurations and model checkpoints.

---

## 8. Research Questions

* **RQ1:** How do class-weighted loss and focal loss affect the detection of illicit transactions compared with ordinary binary cross-entropy?
* **RQ2:** How does imbalance correction affect the fidelity of explanations generated by GNNExplainer and PGExplainer?
* **RQ3:** How does imbalance correction affect explanation stability under minor feature and graph perturbations?
* **RQ4:** Are explanations reproducible across different model-training seeds?
* **RQ5:** Do GNNExplainer and PGExplainer react differently to class-imbalance correction?
* **RQ6:** Does the model rely more on local transaction features or aggregated neighbourhood features after imbalance correction?
* **RQ7:** Is the best-performing model also the model with the most reliable explanations?
* **RQ8:** Does explanation reliability change across different time periods and prediction outcomes?

---

## 9. Research Hypotheses

* **H1:** Class-weighted loss and focal loss will improve illicit-class recall, F1-score or PR-AUC compared with ordinary binary cross-entropy.
* **H2:** Imbalance correction will significantly change explanation fidelity, stability or sparsity.
* **H3:** The model with the highest predictive performance will not necessarily produce the most reliable explanations.
* **H4:** The effect of imbalance correction on explanation reliability will differ between GNNExplainer and PGExplainer.
* **H5:** Explanations for correct predictions will generally be more stable than explanations for incorrect predictions.

---

## 10. Dataset Description

The project uses the **Elliptic Bitcoin dataset**.

### Dataset files
1. `elliptic_txs_features.csv`
2. `elliptic_txs_classes.csv`
3. `elliptic_txs_edgelist.csv`

### Dataset structure
- **Node:** one Bitcoin transaction
- **Directed edge:** Bitcoin payment flow between transactions
- **Label 1:** illicit transaction
- **Label 2:** licit transaction
- **Unknown:** unlabelled transaction
- **Temporal structure:** 49 discrete time steps
- **Cross-timestep edges:** none

### Verified statistics

| Property | Result |
| --- | --- |
| Transaction nodes | 203,769 |
| Directed edges | 234,355 |
| Illicit nodes | 4,545 |
| Licit nodes | 42,019 |
| Unknown nodes | 157,205 |
| Labelled nodes | 46,564 |
| Illicit percentage of labelled nodes | 9.76% |
| Licit-to-illicit ratio | 9.25:1 |
| Time steps | 49 |
| Weakly connected components | 49 |
| Average total degree | 2.30 |
| Median total degree | 2 |
| Maximum total degree | 473 |

### Feature structure
The feature file contains:
- One transaction ID column
- One time-step column
- 165 numerical model features:
  - 93 local transaction features
  - 72 aggregated neighbourhood features

The dataset contains no missing values, infinite feature values, duplicate transaction IDs, duplicate edges or self-loops.

### Important dataset characteristic
Approximately **84.37% of all edges touch an unlabelled node**. Therefore, unknown nodes should remain in the graph for message passing. They should be excluded only from supervised loss calculation and labelled evaluation.

---

## 11. Temporal Distribution Shift

The illicit-transaction rate varies substantially across time.

| Period | Illicit rate among labelled nodes |
| --- | --- |
| Time steps 1–34 | 11.58% |
| Time steps 35–49 | 6.50% |
| Highest—step 13 | 35.97% |
| Lowest—step 46 | 0.28% |

Therefore, the project will strictly use a **temporal evaluation protocol** rather than random splitting.

---

## 12. Proposed Temporal Evaluation

* **Final development period:** Time steps 1–34.
* **Final test period:** Time steps 35–49 (untouched until final testing).
* **Rolling temporal validation folds:**
  1. Train on steps 1–24 and validate on 25–28.
  2. Train on steps 1–28 and validate on 29–31.
  3. Train on steps 1–31 and validate on 32–34.
  4. Retrain the selected configuration using steps 1–34.
  5. Perform final evaluation on steps 35–49.

---

## 13. Proposed Methodology

### Phase 1: Data ingestion and validation
Load and verify the three dataset files, transaction IDs, missing values, edge endpoints, and time steps.

### Phase 2: Graph construction
Construct separate graph components for each time step with 165 numerical attributes, directed edges, and label masks (illicit=1, licit=0, unknown=-1). Unknown nodes are retained for message passing.

### Phase 3: Non-graph baselines
Train Logistic Regression / MLP and Random Forest on tabular features as non-relational benchmarks.

### Phase 4: GraphSAGE model
Implement a two-layer GraphSAGE classifier:
```
165 node features → GraphSAGE Conv → ReLU → Dropout → GraphSAGE Conv → Logits → Illicit Probability
```

### Phase 5: Imbalance-correction experiments
Evaluate under controlled conditions:
- **C0:** Ordinary Binary Cross-Entropy
- **C1:** Class-Weighted Binary Cross-Entropy
- **C2:** Focal Loss

### Phase 6: Post-hoc explanations
Implement **GNNExplainer** and **PGExplainer** to extract important nodes, edges, and features.

### Phase 7: Explanation-reliability evaluation
Evaluate on a fixed test cohort of ~400 transactions (200 illicit, 200 licit across test time steps).

### Phase 8: Statistical comparison
Compare metrics across 3 conditions, 2 explainers, 5 random seeds, and multiple time periods.

---

## 14. Experimental Design

```
3 imbalance conditions × 5 random seeds = 15 trained GraphSAGE models
15 models × 2 explainers = 30 model–explainer combinations
```
Evaluated on the exact same temporal split and explanation cohort.

---

## 15. Evaluation Metrics

### Predictive Metrics
* **Primary:** Illicit Precision, Recall, F1-Score, PR-AUC, Matthews Correlation Coefficient (MCC), Confusion Matrix.
* **Secondary:** ROC-AUC, Balanced Accuracy.
* *Classification threshold tuned on validation data rather than fixed at 0.5.*

### Explanation-Reliability Metrics
* **Fidelity+:** Prediction preservation when retaining explanation elements.
* **Fidelity−:** Prediction degradation when removing explanation elements.
* **Stability:** Explanation consistency under feature and graph perturbations.
* **Reproducibility:** Explanation similarity across different model seeds.
* **Consistency:** Similarity across comparable transactions.
* **Sparsity:** Compactness of the explanation subgraph.
* **Runtime:** Latency per explanation.
* *Matched sparsity comparisons conducted at fixed top-5, top-10, top-20 edges.*

---

## 16. Statistical Analysis
* Mean ± standard deviation, median, IQR, bootstrap 95% CIs.
* Non-parametric tests: Friedman test across C0, C1, C2; pairwise Wilcoxon signed-rank tests with Holm correction.
* Effect-size reporting and correlation analysis between predictive metrics and explanation reliability.

---

## 17. System Architecture & Modules

```
Elliptic dataset → Validation → Graph Construction → Label Masks
  → Non-Graph Baselines & GraphSAGE (C0, C1, C2)
  → Trained Checkpoints & Predictions
  → Explainers (GNNExplainer & PGExplainer)
  → Reliability Evaluation (Fidelity, Stability, Sparsity)
  → Statistical Analysis & Storage
  → Streamlit Web Application Dashboard
```

Offline compute on GPU (Colab/Kaggle) saves model checkpoints, prediction CSVs, and explanation subgraphs. The Streamlit dashboard visualizes these precomputed results interactively.

---

## 18. Streamlit Dashboard Pages (6 Pages)

1. **Page 1: Project Overview** (Problem, RQs, conditions, architecture).
2. **Page 2: Dataset Explorer** (Class distributions, temporal trends, degree stats, feature groups).
3. **Page 3: Model Comparison** (F1, PR-AUC, confusion matrices across C0/C1/C2 and random seeds).
4. **Page 4: Transaction Explorer** (Search tx ID, view label, prediction, probability, interactive 2-hop neighborhood).
5. **Page 5: Explanation Comparison** (Side-by-side GNNExplainer vs PGExplainer subgraphs, edge/feature attributions).
6. **Page 6: Reliability Analytics** (Fidelity vs Sparsity curves, stability boxplots, seed reproducibility, performance-reliability trade-off).

---

## 19. Technology Stack

* **Language:** Python
* **Data & ML:** Pandas, NumPy, Scikit-learn
* **Deep Learning & Graph ML:** PyTorch, PyTorch Geometric (PyG)
* **Explainability:** PyTorch Geometric Explainer (`GNNExplainer`, `PGExplainer`)
* **Stats & Visualization:** SciPy, Statsmodels, Matplotlib, Seaborn, Plotly, NetworkX
* **Web App:** Streamlit
* **Compute:** Google Colab / Kaggle (Offline GPU)
* **Reporting:** IEEE-format research paper draft

---

## 20. Work Plan (16 Weeks)

| Weeks | Work |
| --- | --- |
| 1–2 | Literature review and environment setup |
| 3 | Dataset validation and exploratory data analysis |
| 4 | Tabular baseline models (Random Forest, MLP) |
| 5–6 | Graph construction and GraphSAGE baseline (C0) |
| 7 | Class-weighted BCE (C1) |
| 8 | Focal loss experiments (C2) |
| 9 | Predictive comparison and validation threshold selection |
| 10 | GNNExplainer implementation |
| 11 | PGExplainer implementation |
| 12 | Fidelity and sparsity evaluation |
| 13 | Stability, reproducibility and statistical testing |
| 14 | Streamlit dashboard development |
| 15 | IEEE paper preparation |
| 16 | Final testing, documentation and viva presentation |

---

## 21. Core References

1. M. Weber et al., “Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics,” 2019.
2. W. Hamilton, Z. Ying, and J. Leskovec, “Inductive Representation Learning on Large Graphs,” NeurIPS, 2017.
3. Z. Ying et al., “GNNExplainer: Generating Explanations for Graph Neural Networks,” NeurIPS, 2019.
4. D. Luo et al., “Parameterized Explainer for Graph Neural Network,” NeurIPS, 2020.
5. T. Lin et al., “Focal Loss for Dense Object Detection,” ICCV, 2017.
6. K. Amara et al., “GraphFramEx: Towards Systematic Evaluation of Explainability Methods for Graph Neural Networks,” Learning on Graphs, 2022.
7. M. Fey and J. Lenssen, “Fast Graph Representation Learning with PyTorch Geometric,” ICLR Workshop, 2019.
