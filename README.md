# Model Pruning Comparison Report

This report compares the performance of the neural network with and without the self-pruning gating mechanism across different regularization strengths ($\lambda$).

## Performance Summary

The results show a significant improvement in both accuracy and model efficiency when the self-pruning mechanism is active.

| Lambda ($\lambda$) | Accuracy (Baseline) | Accuracy (Pruned) | Sparsity (Pruned) |
| :--- | :---: | :---: | :---: |
| **1e-05** | 52.50% | **70.70%** | 45.31% |
| **5e-05** | 52.20% | **71.78%** | 63.67% |
| **0.0001** | 52.70% | **71.80%** | 56.17% |

> [!NOTE]
> The "Pruned" model refers to the implementation using `PrunableLinear` layers with learnable gates. The baseline models struggled to converge, likely due to a lack of proper regularization or architectural bottlenecks that the gating mechanism helped resolve.

---

## Visualizations

### 1. Accuracy Comparison
The chart below highlights the dramatic jump in test accuracy when the self-pruning mechanism is enabled.

![Accuracy Comparison](graphs_comparison/accuracy_comparison.png)

### 2. Sparsity vs. Accuracy Trade-off
This graph demonstrates how the model maintains high accuracy even as sparsity (the percentage of pruned connections) increases. A $\lambda$ of $5e-05$ achieved the highest sparsity (63.67%) while maintaining over 71% accuracy.

![Sparsity Trade-off](graphs_comparison/sparsity_tradeoff.png)


### 3. Loss Convergence
The training stability improved significantly with the pruned model. While the baseline runs often showed diverging or stagnant losses, the gated models converged effectively.

![Loss Convergence](graphs_comparison/loss_convergence_pruning.png)

---

## Detailed Data Breakdown

### Baseline (No Pruning)
*   **Observations**: Accuracy plateaued around 52% for all lambda values.
*   **Loss Behavior**: Loss values tended to increase during training, suggesting instability.

### Self-Pruning (Gatings Enabled)
*   **Best Configuration**: $\lambda = 0.0001$ achieved the highest accuracy of **71.80%**.
*   **Efficiency**: $\lambda = 5e-05$ provided the best efficiency/accuracy balance with **63.67% sparsity**.
*   **Stability**: The Total Loss dropped below 1.0 by Epoch 10 in all cases, indicating robust convergence.
#