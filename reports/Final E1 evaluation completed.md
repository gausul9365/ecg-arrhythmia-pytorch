

# **1. Final E1 performance**

Accuracy

# **89.78%**

Macro-F1

# **0.348986**

NLL

# **0.447979**

ECE (15 bins)

# **0.043839**

Brier Score: **0.180773**

Temperature: **1.409610**

## **2. Per-class performance**

| Class | Precision | Recall | F1     | PR-AUC |
| ----- | --------- | ------ | ------ | ------ |
| N     | 0.9342    | 0.9569 | 0.9454 | 0.9145 |
| S     | 0.0600    | 0.0152 | 0.0243 | 0.0276 |
| V     | 0.8570    | 0.6978 | 0.7693 | 0.8306 |
| F     | 0.0039    | 0.0129 | 0.0060 | 0.0148 |
| Q     | 0         | 0      | 0      | 0.0005 |

N = Normal, S = Supraventricular ectopic, V = Ventricular ectopic, F = Fusion, Q = Unknown.

Important limitation

The model performs well on N and V, but minority-class recognition remains extremely weak.

- S: only 28 of 1,837 correctly detected.
- F: only 5 of 388 correctly detected.
- Q: none of 7 correctly detected.

This means 89.78% accuracy does not represent balanced arrhythmia detection.

## **3. Confusion matrix analysis**

Rows represent actual classes; columns represent predicted classes.

| Actual ↓ / Predicted → | N      | S   | V     | F     | Q |
| ---------------------- | ------ | --- | ----- | ----- | - |
| N                      | 42,328 | 419 | 360   | 1,128 | 0 |
| S                      | 1,804  | 28  | 5     | 0     | 0 |
| V                      | 800    | 19  | 2,247 | 154   | 0 |
| F                      | 372    | 1   | 10    | 5     | 0 |
| Q                      | 6      | 0   | 0     | 1     | 0 |

### **What does this reveal?**

**Problem 1: S-class detection**

The model misses 1,809 out of 1,837 S beats.

**Problem 2: F-class detection**

The model misses 383 out of 388 F beats.

**Problem 3: Q-class detection**

The model never predicts Q.

**Problem 4: False F predictions**

The model predicts F 1,288 times, but only 5 are correct.

This is a major precision problem.

## **4. Comparison with historical E0**

| Metric   | E0     | E1           |
| -------- | ------ | ------------ |
| Accuracy | 0.8353 | **0.897780** |
| Macro-F1 | 0.3471 | 0.348986     |
| N F1     | 0.9076 | **0.945402** |
| S F1     | 0.0261 | 0.024306     |
| V F1     | 0.7772 | 0.769257     |
| F F1     | 0.0248 | 0.005967     |
| Q F1     | 0      | 0            |

E1 improves accuracy substantially, but Macro-F1 improves only slightly.

This is an important research finding: improving overall accuracy does not necessarily improve minority-class recognition.

The historical E0 and final E1 results are separate evaluations. We should not interpret their small Macro-F1 difference as proof of a statistically significant improvement.

## **5. Calibration results**

**E1 calibration**

| Metric                | Result   |
| --------------------- | -------- |
| Temperature           | 1.409610 |
| Validation NLL before | 0.474808 |
| Validation NLL after  | 0.443148 |
| DS2 NLL after scaling | 0.447979 |
| DS2 ECE               | 0.043839 |
| DS2 Brier             | 0.180773 |

Temperature scaling was fitted on validation data only. DS2 was used only to evaluate the final calibrated model.

We have not calculated uncalibrated E1 DS2 NLL, ECE and Brier in this run, so we cannot claim that calibration improved those DS2 metrics.

# **6. Final research interpretation**

Here is what we can honestly claim:

1. E1 achieved the highest validation Macro-F1 among E0–E3.
2. E1 achieved 89.78% accuracy and 0.348986 Macro-F1 on the patient-disjoint DS2 test set.
3. N and V classes have substantially better recognition than S, F and Q.
4. Temperature scaling reduced validation NLL from 0.474808 to 0.443148.
5. Minority-class performance remains the major limitation.

**Clinical caution:** This is a research prototype, not a clinically validated diagnostic system. Its poor S/F/Q detection makes it unsuitable for clinical decision-making.

