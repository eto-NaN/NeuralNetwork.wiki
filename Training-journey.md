# Journey of Neural Network Training - Chess Position Classifier

**Objective:** Classify chess positions as Nothing, Check White/Black, or Checkmate White/Black

---

## Table of Contents

1. [Initial Setup & Baseline](#1-initial-setup--baseline)
2. [Major Architecture Changes](#2-major-architecture-changes)
3. [Dataset Engineering](#3-dataset-engineering)
4. [Training Iterations](#4-training-iterations)
5. [Final Results](#5-final-results)
6. [Conclusion](#6-conclusion)
7. [Key files & commands](#7-files--commands-reference)

---

## 1. Initial Setup & Baseline

### 1.1 First Network Generation

**Configuration:**
```
learning_rate = 0.05
epochs = 200
batch_size = 64
patience = 20
train_ratio = 0.8
hidden_layers = [128, 64]
weight_min = -0.2, weight_max = 0.2
bias_min = -0.1, bias_max = 0.1
lr_decay_enabled = false
```

**Dataset Construction:**
```bash
head -5000 dataset/check/10_pieces.txt > train_large
head -5000 dataset/nothing/10_pieces.txt >> train_large
head -5000 dataset/checkmate/10_pieces.txt >> train_large
# ... (repeated for 20_pieces and many_pieces)
```

**Method:** Generated 4 networks with random initialization

### 1.2 Baseline Results

**Metrics Explanation:**
- **val_acc** (validation accuracy): Percentage of correctly classified examples on the validation set (unseen data)
- **val_loss** (validation loss): Cross-entropy loss on the validation set (lower is better)
- **train_loss** (training loss): Cross-entropy loss on the training set (lower is better)
- **Overfitting**: Difference between train_loss and val_loss (lower means better generalization)

| Metric | Network 1 | Network 2 | Network 3 ✅ | Network 4 |
|--------|-----------|-----------|-------------|-----------|
| **val_acc** | 41.69% | 40.50% | **43.11%** | 42.36% |
| **val_loss** | 0.219544 | 0.218753 | 0.219139 | 0.219844 |
| **train_loss** | 0.219156 | 0.218280 | 0.218690 | 0.219715 |
| **Overfitting** | 0.000388 | 0.000473 | 0.000449 | 0.000129 |

**Best Network:** Network 3 (43.11% validation accuracy)

### 1.3 Early Optimization Attempts

**Tried:**
- Increased epochs to 500
- Changed batch_size to 100

**Result:** Still stuck around **43% validation accuracy** ❌

**Conclusion:** Architecture and initialization method were limiting factors.

---

## 2. Major Architecture Changes

### 2.1 Introduction of Modern Deep Learning Techniques

**Key Changes:**
1. ✅ **He Initialization** (instead of random uniform)
2. ✅ **ReLU Activation** (instead of sigmoid)
3. ✅ **Softmax + Cross-Entropy** (instead of MSE)
4. ✅ **Dropout Regularization** (rates: 0.2, 0.2, 0.1, 0.0, 0.0)
5. ✅ **Mini-batch Training** (batch_size = 64)
6. ✅ **Learning Rate Decay** (rate=0.9, step=20)

**New Configuration (`configs/optimized.conf`):**
```
learning_rate = 0.005
epochs = 150
batch_size = 64
patience = 25
train_ratio = 0.85
hidden_layers = [256, 128, 64]
lr_decay_enabled = true
lr_decay_rate = 0.9
lr_decay_step = 20
```

**New Architecture:**
- Input: 833 features (FEN encoding: 64×13 pieces + 1 active_color)
- Hidden: [256, 128, 64] neurons
- Output: 5 classes (Check Black/White, Checkmate Black/White, Nothing)
- Total parameters: **254,981**

### 2.2 Breakthrough Results

**Training Command:**
```bash
./my_torch_analyzer --train --config configs/optimized.conf \
  --save optimized_network.nn NO train_dataset
```

**Training Progress:**
```
Epoch 0:  val_acc=33.63%, val_loss=1.539282
Epoch 6:  val_acc=43.89%, val_loss=1.258934  ← Matched old baseline
Epoch 15: val_acc=50.04%, val_loss=1.019719  ← Broke 50% barrier!
Epoch 30: val_acc=52.52%, val_loss=0.968213
Epoch 46: val_acc=53.93%, val_loss=0.938231
Epoch 67: val_acc=56.30%, val_loss=0.908134
Epoch 78: val_acc=56.96%, val_loss=0.894314
```

**Impact:** 
- **+13.85% improvement** over baseline (43.11% → 56.96%)
- Proved modern techniques work for this problem

---

## 3. Dataset Engineering

### 3.1 Initial Dataset Issues

**Problem Discovered:** Original `train_dataset` (18,000 examples) was **imbalanced**:
```
Nothing:          6000 (33.33%)
Check Black:      2784 (15.47%)
Check White:      3216 (17.87%)
Checkmate Black:  2712 (15.07%)
Checkmate White:  3288 (18.27%)
```

**Max/Min Ratio:** 2.2:1 → Causes bias toward Nothing

### 3.2 Dataset Generation

**Approach:** Created balanced datasets

**Process:**
- Sampled examples from source data files
- Used `shuf` for randomization with fixed seeds
- Combined multiple sources to ensure class balance

**Examples:**
```bash
cat dataset/nothing/*.txt | shuf --random-source=<(seq 42) | head -2520 > train_proper.txt
cat dataset/check/*.txt | grep "Check White" | shuf --random-source=<(seq 42) | head -2520 >> train_proper.txt
cat dataset/check/*.txt | grep "Check Black" | shuf --random-source=<(seq 42) | head -2520 >> train_proper.txt
cat dataset/checkmate/*.txt | grep "Checkmate White" | shuf --random-source=<(seq 42) | head -2520 >> train_proper.txt
cat dataset/checkmate/*.txt | grep "Checkmate Black" | shuf --random-source=<(seq 42) | head -2520 >> train_proper.txt
shuf --random-source=<(seq 42) train_proper.txt -o train_proper.txt
```

### 3.3 Datasets Created

| Dataset | Size | Distribution | Purpose |
|---------|------|--------------|---------|
| **train_proper.txt** | 12,600 | 20% each class | Balanced training ✅ |
| **test_proper.txt** | 2,700 | 20% each class | Final evaluation ✅ |
| **valid_proper.txt** | 2,700 | 20% each class | Validation set ✅ |
| **train_nothing_heavy.txt** | 12,000 | 50% Nothing, 12.5% others | Fix Nothing recognition |
| **train_nothing_emphasis.txt** | 12,000 | 33% Nothing, 16.7% others | Moderate emphasis |

---

## 4. Training Iterations

### 4.1 The "Nothing Problem" Discovery

**Network:** `final_network.nn`

**Results on test_proper.txt:**
- Binary: 80.6%
- 3-class: 59.8%
- 5-class: 59.8%

**Analysis:**
- Network predicted Check/Checkmate almost always
- Completely ignored "Nothing" positions
- High overall accuracy was misleading (due to 80% Check examples in binary mode)

### 4.2 Attempt 1: nothing_fix.nn

**Approach:** Increase Nothing in dataset (33% Nothing)

**Results:**
- Binary: 66.11%
- 3-class: 45.15%
- 5-class: 45.15%

**Problem:** Over-predicted Checkmate, under-predicted Check

### 4.3 Attempt 2: nothing_fix_v2.nn

**Approach:** Continue training `nothing_fix.nn` on `train_nothing_heavy.txt` (50% Nothing)

**Configuration (`configs/continue_training.conf`):**
```
learning_rate = 0.0005  ← Very low
epochs = 300
patience = 50
```

**Results:** **OVER-CORRECTED** ❌
- Binary: 45.15% (worse than baseline!)
- Network now predicted Nothing everywhere

**Training Log:**
```
Epoch 0:   val_acc=49.06%
Epoch 100: val_acc=55.28%
Epoch 200: val_acc=55.50%
Epoch 299: val_acc=55.78%
```

**Problem:** Stuck in local minimum, only +6.72% improvement in 300 epochs

### 4.4 Attempt 3: fresh_network.nn

**Approach:** Train from scratch with 50% Nothing emphasis

**Configuration (`configs/fresh_nothing_focus.conf`):**
```
learning_rate = 0.01  ← High to escape local minima
epochs = 300
batch_size = 128
patience = 40
lr_decay_enabled = true
lr_decay_rate = 0.92
lr_decay_step = 20
hidden_layers = [256, 128, 64]
dropout_rates = [0.3, 0.2, 0.1, 0.05, 0.0]
```

**Training Progress:**
```
Epoch 0:   val_acc=50.39%, val_loss=1.438104
Epoch 10:  val_acc=55.33%, val_loss=1.020274
Epoch 50:  val_acc=55.17%, val_loss=1.009177
Epoch 100: val_acc=55.28%, val_loss=1.002688
Epoch 290: val_acc=59.17%, val_loss=0.898594
Epoch 299: val_acc=58.94%, val_loss=0.897330
```

**Final Results:**
- Binary: 66.04%
- 3-class: 51.78%
- 5-class: 51.78%

**Problem:** Opposite issue - good at Nothing, bad at Check

### 4.5 Attempt 4: balanced_network.nn

**Approach:** Perfectly balanced dataset (20% each class)

**Dataset:** `train_proper.txt` (2,520 examples per class)

**Configuration:** Same as `fresh_nothing_focus.conf`

**Training Progress:**
```
Epoch 0:   val_acc=20.69%, val_loss=1.605623
Epoch 100: val_acc=62.17%, val_loss=0.852480  ← Best
Epoch 282: val_acc=59.37%, val_loss=0.874154
Epoch 299: val_acc=58.99%, val_loss=0.871546
```

**Final Results:**
- Binary: 81.63%
- 3-class: 61.78%
- 5-class: 61.78% ✅ (objective 60% met!)

**Problem:** Strong bias toward predicting Check (97% of the time in binary mode)

### 4.6 Attempt 5: my_torch_network.nn (Current Best)

**Approach:** Unknown exact configuration (from earlier training)

**Results on all datasets (Train/Valid/Test):**

| Dataset | Binary | 3-Class | 5-Class |
|---------|--------|---------|---------|
| Train | 83.04% | 70.33% | 70.33% |
| Valid | 83.48% | 70.19% | 70.19% |
| Test | 83.41% | 70.26% | 70.26% |

**Per-class Performance (Test set):**
- Check Black: 62.96%
- Check White: 58.33%
- Checkmate Black: 78.52%
- Checkmate White: 86.85%
- Nothing: 64.63%

**Strengths:**
- ✅ Consistent across all datasets (no overfitting)
- ✅ All classes >58% (balanced learning)

### 4.7 Attempt 6: large_network.nn

**Approach:** Increase network capacity (3x parameters)

**Configuration (`configs/large_network.conf`):**
```
learning_rate = 0.005
epochs = 400
batch_size = 64
patience = 50
hidden_layers = [512, 256, 128]  ← Larger!
dropout_rates = [0.4, 0.3, 0.2, 0.1, 0.0]
```

**Architecture:**
- Input: 833
- Hidden: [512, 256, 128]
- Output: 5
- Total parameters: **~700,000** (vs 255,000)

**Training Progress:**
```
Epoch 0:   val_acc=~20%, val_loss=~1.6
Epoch 100: val_acc=~60%, val_loss=~0.87
Epoch 303: val_acc=62.17%, val_loss=0.852480  ← Best
Epoch 319: val_acc=61.43%, val_loss=0.861949
```

**Final Results:**
- Binary: 83.52% (+0.11% vs my_torch_network)
- 3-class: 69.63% (-0.63%)
- 5-class: 69.63% (-0.63%)

**Conclusion:** **No improvement from larger network** → Problem is not capacity!

---

## 5. Final Results

### 5.1 Network Comparison

| Network | Binary | 3-Class | 5-Class | Nothing | Check | Status |
|---------|--------|---------|---------|---------|-------|--------|
| **Baseline (Network 3)** | - | - | ~43% | - | - | Early attempt |
| **optimized_network** | - | - | ~57% | - | - | First modern architecture |
| **final_network** | 80.6% | 59.8% | 59.8% | **4.81%** ❌ | Good | Nothing ignored |
| **nothing_fix** | 66.11% | 45.15% | 45.15% | 51.11% | Bad | Over-corrected |
| **nothing_fix_v2** | **45.15%** | 45.15% | - | 82.59% | **35%** ❌ | Worse |
| **fresh_network** | 66.04% | 51.78% | 51.78% | **81.67%** ✅ | **15-20%** ❌ | Opposite problem |
| **balanced_network** | 81.63% | 61.78% | **61.78%** | **11.48%** ❌ | **76-78%** ✅ | Biased to Check |
| **my_torch_network** ✅ | **83.41%** | **70.26%** ✅ | **70.26%** ✅ | **64.63%** | **60-63%** | **BEST** |
| **large_network** | 83.52% | 69.63% | 69.63% | - | - | No improvement |

<img width="707" height="398" alt="image" src="https://github.com/user-attachments/assets/7a96eda0-0910-449f-90a0-068fec99bd62" />

### 5.2 Best Network - my_torch_network.nn

**Final Metrics:**
```
Binary:   83.41%
3-Class:  70.26%
5-Class:  70.26%
```

**Class-by-class Accuracy:**
- Check Black: 62.96%
- Check White: 58.33%
- Checkmate Black: 78.52%
- Checkmate White: 86.85%
- Nothing: 64.63%

**Key Achievements:**
- ✅ No overfitting (consistent on train/valid/test)
- ✅ All classes >58% (balanced)

---

## 6. Conclusion

### 6.1 Achievements

✅ **Improved from 43% to 70%** (+27% improvement)
✅ **Balanced learning** (all classes >58%)  
✅ **No overfitting** (consistent train/valid/test)

### 6.2 Limitations

❌ **Binary: 83.41%** (Good but not enough)   
❌ **Check detection:** Still challenging (58-63%)  

---

## 7. Files & Commands Reference

### 7.1 Key Files

**Networks:**
- `my_torch_network.nn` - Best performer (70.26% 5-class, 83.41% binary)
- `large_network.nn` - Larger capacity (no improvement)

**Datasets:**
- `train_proper.txt` - Balanced 12,600 examples (20% each class)
- `test_proper.txt` - Test set 2,700 examples (20% each class)
- `valid_proper.txt` - Validation 2,700 examples (20% each class)

**Configs:**
- `configs/optimized.conf` - Standard training config
- `configs/large_network.conf` - Larger network config
- `configs/fresh_nothing_focus.conf` - High LR for from-scratch training

### 7.2 Essential Commands

**Generate balanced dataset:**
```bash
cat dataset/*/*.txt | shuf --random-source=<(seq 42) > train_proper.txt
```

**Train from scratch:**
```bash
./my_torch_analyzer --train --save network.nn \
  --config configs/optimized.conf \
  nonexistent.nn train_proper.txt
```

**Test network:**
```bash
./my_torch_analyzer --predict network.nn test_proper.txt | python3 predict_analyzer.py test_proper.txt
```
