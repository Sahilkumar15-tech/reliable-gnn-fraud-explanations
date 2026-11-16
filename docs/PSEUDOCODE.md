# Capstone Project: Algorithmic Pseudocode Reference
**Project**: Reliability of Post-Hoc Explanations in Imbalance-Corrected GNN Fraud Detection  
**Student**: Sahil Kumar (SRN: PES1PG25CA423) · Guide: Dr. Sujatha V (Professor)  
**Institution**: Department of Computer Applications, PES University  

---

## Algorithm 1: Strict Temporal GraphSAGE Training with Masked Loss
```text
Algorithm 1: Temporal GraphSAGE Training & Semi-Supervised Masking
================================================================================
Input  : 49 Temporal Discrete Graphs {G_1, G_2, ..., G_49} from Elliptic Dataset
         Hyperparameters: in_channels=165, hidden=128, out=1, dropout=0.3, lr=0.001
         Loss Condition: C0 (Standard BCE), C1 (Weighted BCE), or C2 (Focal Loss)
Output : Trained Checkpoint (.pt), Calibrated Threshold theta*, Test Metrics

1. Initialize Model:
   - M <- GraphSAGEClassifier(165, 128, 1, dropout=0.3, aggr="mean")
   - Optimizer <- Adam(lr=0.001, weight_decay=1e-4)

2. Temporal Partitioning (Zero Temporal Leakage):
   - Training Timesteps   : t in {1, 2, ..., 31}
   - Validation Timesteps : t in {32, 33, 34}
   - Test Timesteps (Holdout): t in {35, 36, ..., 49}

3. Training Loop (Epoch = 1 to Max_Epochs):
   For each epoch do:
       M.train()
       For timestep t = 1 to 31 do:
           opt.zero_grad()
           
           // Step A: Forward pass over full topological graph (including unknown nodes)
           logits <- M(G_t.x, G_t.edge_index)
           
           // Step B: Mask out unknown nodes (y == -1)
           labeled_mask <- (G_t.y != -1)
           
           // Step C: Calculate loss strictly on known labeled nodes
           loss <- Criterion(logits[labeled_mask], G_t.y[labeled_mask])
           
           loss.backward()
           opt.step()
       End For

       // Step D: Validate on steps 32-34 and apply Early Stopping
       val_pr_auc <- Evaluate_PR_AUC(M, {G_32, G_33, G_34})
       If val_pr_auc improved then save best_weights else track patience
   End For

4. Threshold Calibration:
   - Load best_weights into M
   - Find threshold theta* in [0.05, 0.95] that maximizes F1 on validation steps 32-34

5. Test Evaluation:
   - Evaluate M on holdout future test graphs {G_35, ..., G_49} using threshold theta*
================================================================================
```

---

## Algorithm 2: Post-Hoc GNNExplainer Attribution
```text
Algorithm 2: GNNExplainer Post-Hoc Subgraph Attribution
================================================================================
Input  : Trained GraphSAGE Model M, Target Transaction Node v, Local 2-Hop Subgraph G_v
Output : Top Edge Importance Mask M_edge, Top Feature Importance Mask M_feat

1. Extract local 2-hop computational neighborhood around node v:
   - Nodes V_sub, Edges E_sub, Features X_sub

2. Initialize Learnable Attribution Masks:
   - Continuous edge mask M_edge in [0, 1] for all e in E_sub
   - Continuous feature mask M_feat in [0, 1] for all 165 features

3. Optimization Objective (Maximize Mutual Information):
   For step = 1 to 100 do:
       // Apply sigmoid-relaxed masks to subgraph
       masked_X <- X_sub * sigma(M_feat)
       masked_E <- E_sub weighted by sigma(M_edge)
       
       // Forward pass on masked subgraph
       y_masked <- M(masked_X, masked_E)
       
       // Loss = Cross-Entropy(y_masked, y_original) + Regularization(Entropy + Sparsity)
       loss_exp <- -CrossEntropy(y_masked, y_original) + lambda_1 * Sparsity(M_edge) + lambda_2 * Entropy(M_feat)
       
       Optimize M_edge, M_feat via Adam
   End For

4. Return top ranked edges and top ranked features as forensic explanation.
================================================================================
```

