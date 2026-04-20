# Neural Network Self-Pruning Analysis

A PyTorch implementation of self-pruning neural networks with learnable gating mechanisms, demonstrating significant accuracy improvements and model sparsity through neural network pruning techniques.

## Overview

This project implements a self-gating pruning mechanism that allows neural networks to learn which connections are important during training. By introducing learnable gate scores on network weights, the model can dynamically prune less important connections while maintaining or even improving accuracy.

### Key Results

The self-pruning mechanism achieves **18-20% accuracy improvement** compared to baseline models across different regularization strengths:

| Lambda (λ) | Baseline Accuracy | Pruned Accuracy | Model Sparsity |
|:---:|:---:|:---:|:---:|
| 1e-05 | 52.50% | **70.70%** | 45.31% |
| 5e-05 | 52.20% | **71.78%** | 63.67% |
| 0.0001 | 52.70% | **71.80%** | 56.17% |

## Project Structure

### Files

- **`self_pruning.ipynb`** - Jupyter notebook containing the main implementation and training loop for the self-pruning model
- **`comparison_analysis.py`** - Implements the pruning architecture including `PrunableLinear` layers and `PrunableConvNet` model with sparsity loss computation
- **`generate_report.py`** - Generates visualization plots comparing accuracy and sparsity trade-offs between baseline and pruned models
- **`pruning_report.md`** - Detailed analysis report with performance metrics and visualizations

## Model Architecture

### PrunableLinear Layer

A custom linear layer that implements learnable gating:
- Learnable weight matrix (W)
- Learnable gate scores that control connection importance
- Sigmoid activation to generate gate values between 0 and 1
- Temperature parameter for controlling gate sharpness

```python
pruned_weights = weight * sigmoid(gate_scores / temperature)
```

### PrunableConvNet

The neural network architecture consists of:
1. **Convolutional blocks**: 2 conv layers with ReLU and MaxPool
2. **Fully connected layers**: 2 prunable linear layers with gating
3. **Output**: 10-class classification head

## Key Features

- **Learnable Pruning**: Gate scores are learned alongside network weights through backpropagation
- **Sparsity Control**: Configurable sparsity loss term (λ) to balance accuracy and model compression
- **Temperature Annealing**: Dynamic temperature scheduling for progressive gate sharpening
- **Comprehensive Analysis**: Automated comparison against non-pruned baselines

## Getting Started

### Requirements

- Python 3.8+
- PyTorch
- TorchVision
- Matplotlib
- NumPy

### Installation

```bash
pip install torch torchvision matplotlib numpy
```

### Usage

1. **Run the Jupyter notebook** to train the model:
   ```bash
   jupyter notebook self_pruning.ipynb
   ```

2. **Generate comparison analysis**:
   ```bash
   python comparison_analysis.py
   ```

3. **Create visualizations**:
   ```bash
   python generate_report.py
   ```

## Results & Analysis

### Accuracy Improvement

The pruned models consistently outperform baseline models by 18-20%, suggesting that the gating mechanism helps with regularization and convergence.

### Model Sparsity

- **Highest sparsity**: 63.67% at λ=5e-05 (63.67% of connections pruned)
- **Accuracy-Sparsity trade-off**: The model maintains >71% accuracy while achieving significant compression
- **Efficiency gain**: ~64% reduction in model parameters with minimal accuracy loss

### Training Dynamics

- **Smoother convergence**: Pruned models show more stable loss curves
- **Regularization effect**: The sparsity loss acts as an effective regularizer
- **Flexibility**: Different λ values allow tuning the pruning-accuracy trade-off

## Future Improvements

- Fine-tune temperature annealing schedule for better convergence
- Experiment with different pruning patterns (structured vs. unstructured)
- Extend to larger datasets (ImageNet, CIFAR-100)
- Compare with other pruning methods (magnitude pruning, knowledge distillation)
- Hardware efficiency evaluation on edge devices

## References

This implementation is inspired by learnable gating mechanisms in neural network pruning literature. The approach demonstrates that learned pruning can be more effective than post-hoc pruning methods.