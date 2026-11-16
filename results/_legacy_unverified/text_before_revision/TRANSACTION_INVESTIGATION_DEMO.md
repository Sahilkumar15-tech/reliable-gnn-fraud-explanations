# Transaction Investigation Lab

## Purpose

The lab separates two scientifically different demonstrations:

1. **Blind validation:** conceal the label of a held-out labelled transaction,
   compare C0/C1 predictions, and reveal the label only at the end.
2. **Unknown-label investigation:** run genuine checkpoint inference for an
   Elliptic node whose ground-truth class is unavailable.

No generated fallback probabilities or explanation masks are permitted.

## Local prerequisites

These existing project artifacts must be present:

```text
data/processed/elliptic_temporal_graphs.pt
models/checkpoints/graphsage_C0_seed42.pt
models/checkpoints/graphsage_C1_seed42.pt
```

Install the environment and verify exact inference:

```powershell
python -m pip install -r requirements.txt
python .\scripts\verify_transaction_investigation.py
```

The verifier reruns C0/C1 for the three saved demonstration transactions and
requires the live probabilities to match the saved CSV evidence within CSV
rounding tolerance.

Launch the dashboard:

```powershell
python -m streamlit run .\dashboard\app.py
```

Open **Transaction Investigation Lab**.

## Recommended demonstration

1. Open **Blind validation**.
2. Select transaction `199945135`.
3. Keep the label hidden.
4. Show C0 probability `0.066622` and C1 probability `0.976237`.
5. Explain that only the imbalance treatment changed.
6. Reveal the licit ground truth: C0 is correct; C1 is a false positive.
7. Open **Genuine unknown investigation** and run one deterministic candidate.
8. State that correctness is unavailable because the dataset label is unknown.
9. Open **Real explanation** and run C0 and C1 separately for the same ID.

## Explanation claims

- A single GNNExplainer run is a transaction explanation, not a reliability conclusion.
- Repeat seeds 42–46 to study explainer run-to-run stability.
- This is not model-seed reproducibility: only model seed 42 currently exists.
- C2 and PGExplainer remain pending.
- Elliptic feature names are anonymized; report feature indices and whether they
  belong to the 93 local or 72 aggregated model inputs.
