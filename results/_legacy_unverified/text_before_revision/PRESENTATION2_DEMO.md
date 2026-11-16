# Presentation-2 live demo

## Before leaving for the presentation

1. Restore the local `data/processed/` files if you want to demonstrate checkpoint inference or graph neighbourhood extraction. The evidence-only dashboard does not need raw data.
2. From the project root, run:

```bash
python scripts/check_presentation2_integrity.py
streamlit run dashboard/app.py
```

3. Confirm the integrity script prints `PASS` and open every dashboard page once.
4. Keep `notebooks/06_presentation2_demo.ipynb` open as the offline fallback.

## Six-minute demonstration sequence

1. **Home — 40 seconds:** state that Presentation-2 covers EDA, temporal evaluation, graph construction and C0/C1; C2 and explainers are next phase.
2. **Dataset Explorer — 60 seconds:** show 203,769 nodes, 234,355 edges, 49 time steps and the declining illicit rate in the later test period. Explain why random splitting would leak temporal information.
3. **Model Comparison — 90 seconds:** show verified baselines and C0/C1. State the negative result honestly: C1 is worse than C0 at validation-tuned thresholds on the later test period.
4. **Transaction Explorer — 90 seconds:** select the three evidence categories and show one real transaction from each:
   - illicit correctly detected by both;
   - C0/C1 decisions differ;
   - licit correctly classified by both.
5. **Explanation/Reliability pages — 40 seconds:** show that the pages are intentionally marked pending rather than displaying fabricated values.
6. **Close — 20 seconds:** explain that C2, five seeds, the real 400-node cohort and explainer reliability are the next milestones.

## Key verified numbers

- Test set: 16,670 labelled transactions, including 1,083 illicit.
- C0: threshold 0.66; F1 0.6522; PR-AUC 0.6580; precision 0.8548; recall 0.5272.
- C1: threshold 0.91; F1 0.6173; PR-AUC 0.6116; precision 0.7520; recall 0.5235.
- C1 training-only final `pos_weight`: 26,432 / 3,462 = 7.634893.

## Offline recovery

If Streamlit fails, open the executed notebook and saved PNG/CSV evidence. Do not retrain during the presentation. If processed graph files are missing, say that large generated artifacts remain on the development machine and demonstrate saved checkpoint metadata, predictions and metrics instead.

## Statements to avoid

- Do not say C2 is complete.
- Do not claim any GNNExplainer/PGExplainer numerical result.
- Do not say C1 improved performance; it did not on this test set.
- Do not present `outputs/demo/` as verified evidence.
