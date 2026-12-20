# Vehicle Fault Classification — Experimental Results

## 1. Overview

This document records the initial machine-learning experiments conducted using 2024 DVSA MOT defect data.

The objective was to investigate whether machine-learning techniques could classify standardised MOT defect descriptions into predefined fault families, and whether incorporating vehicle component information improved classification performance.

The experiments focused on six vehicle component categories:

- Brakes
- Suspension
- Tyres
- Lighting
- Steering
- Visibility

The classification target consisted of 46 predefined fault families in the wider taxonomy. Due to ambiguity and insufficient distinct descriptions, the primary text-classification dataset was restricted to 34 eligible families.

**Important scope distinction:** The experiments classify historical MOT defect descriptions. They do not directly evaluate natural-language symptom diagnosis from drivers.

## 2. Dataset preparation

The prepared dataset contained:

| Metric | Training | Testing |
|---|---:|---:|
| MOT defect records | 839,372 | 367,736 |
| Distinct MOT tests | 692,851 | 332,098 |
| Distinct vehicles | 665,189 | 306,521 |
| RFR identifiers | 85 | 51 |
| Unique descriptions | 72 | 41 |
| Fault families | 34 | 34 |

The original 188 included RFR identifiers were filtered to 136 identifiers representing 34 families with at least two distinct unambiguous descriptions.

Twelve ambiguous descriptions were excluded from the primary text-only experiment.

The training and testing partitions were validated to ensure zero overlap in:

- Vehicle identifiers
- RFR identifiers
- Normalised defect descriptions

This provided separation between the descriptions and vehicles used for model development and held-out evaluation.

## 3. Experimental methodology

### 3.1 Text representation

TF-IDF was used to transform standardised defect descriptions into numerical feature vectors.

The vectoriser used:

- Lowercase text normalisation
- Unigrams and bigrams
- Sublinear term frequency scaling
- A minimum document frequency of one

### 3.2 Classification algorithms

Two supervised classification algorithms were investigated:

1. Logistic Regression
2. Linear Support Vector Classification (LinearSVC)

Both used balanced class weights to account for differences in fault-family representation.

### 3.3 Feature configurations

Two feature configurations were evaluated:

**Text-only:** TF-IDF representations of standardised DVSA defect descriptions.

**Component-aware:** TF-IDF representations combined with one-hot encoded component categories.

Component category was obtained from the DVSA inspection taxonomy. It represents additional structured context rather than an independently predicted feature.

### 3.4 Evaluation metrics

The following metrics were used:

- Accuracy
- Macro precision
- Macro recall
- Macro-F1

Macro-F1 was prioritised because the fault families were imbalanced and performance across individual classes was important.

## 4. Experiment 1 — Original held-out evaluation

The first evaluation compared text-only and component-aware Logistic Regression models using the original held-out test set.

The models were trained using 72 unique descriptions and evaluated using 41 unseen descriptions across 34 fault families.

| Metric | Text-only | Component-aware |
|---|---:|---:|
| Accuracy | 53.66% | 65.85% |
| Macro precision | 45.83% | 56.13% |
| Macro recall | 54.90% | 63.73% |
| Macro-F1 | 48.43% | 57.96% |

The component-aware model achieved higher scores across all four metrics.

The number of correctly classified descriptions increased from 22 to 27.

However, the test set was small, with most fault families represented by only one test description. Consequently, the results should be interpreted as preliminary.

## 5. Experiment 2 — Leave-one-description-out cross-validation

A second evaluation used leave-one-description-out cross-validation.

Only families containing at least two unique training descriptions could participate. This reduced the evaluation scope to:

- 58 unique descriptions
- 20 fault families
- 14 excluded single-description families

For each fold, one description was held out while the remaining descriptions were used for training. Preprocessing was fitted independently within each fold.

| Metric | Text-only Logistic Regression | Component-aware Logistic Regression |
|---|---:|---:|
| Accuracy | 44.83% | 51.72% |
| Macro precision | 38.52% | 48.75% |
| Macro recall | 46.67% | 51.67% |
| Macro-F1 | 41.02% | 48.78% |
| Correct predictions | 26/58 | 30/58 |

The component-aware model achieved higher results across all four metrics.

### 5.1 Per-family analysis

The component-aware model improved observed accuracy for several families, including:

- Mirrors and rear visibility: 0% to 100%
- Service brake performance and imbalance: 0% to 33.3%
- Steering ball joints and track rod ends: 33.3% to 66.7%
- Headlamp operation, condition and compatibility: 83.3% to 100%

Performance declined for:

- Registration plate lamps: 100% to 66.7%
- Steering rack and gaiters: 50% to 0%

These results demonstrate that additional component information did not improve every individual family.

The per-family percentages are based on very few examples and should be treated as exploratory.

## 6. Experiment 3 — LinearSVC comparison

LinearSVC was introduced to investigate whether an alternative linear classification algorithm could improve performance.

The same 58 descriptions, 20 families and leave-one-description-out evaluation procedure were used.

| Configuration | Accuracy | Macro precision | Macro recall | Macro-F1 | Correct |
|---|---:|---:|---:|---:|---:|
| Logistic Regression — Text | 44.83% | 38.52% | 46.67% | 41.02% | 26 |
| Logistic Regression — Component-aware | 51.72% | 48.75% | 51.67% | 48.78% | 30 |
| LinearSVC — Text | 48.28% | 41.13% | 50.00% | 44.01% | 28 |
| LinearSVC — Component-aware | 51.72% | 47.52% | 50.83% | 47.61% | 30 |

Component-aware Logistic Regression achieved the highest macro-F1 of 48.78%.

Component-aware LinearSVC achieved the same accuracy but a slightly lower macro-F1 of 47.61%.

The difference between the two component-aware algorithms was small, so the results do not establish definitive superiority of one algorithm.

## 7. Paired prediction analysis

The predictions from the two Logistic Regression configurations were compared across the same 58 descriptions.

| Outcome | Descriptions |
|---|---:|
| Errors corrected by component-aware model | 6 |
| Previously correct predictions made incorrect | 2 |
| Unchanged outcomes | 50 |
| Net additional correct predictions | 4 |

An exploratory exact binomial comparison of the eight discordant outcomes produced a p-value of 0.2891.

This result does not provide sufficient evidence of a statistically significant difference at the conventional 0.05 threshold.

Furthermore, leave-one-description-out predictions share overlapping training datasets. The independence assumptions required for straightforward inferential interpretation are therefore not fully satisfied. The p-value should not be treated as definitive statistical evidence.

## 8. Overall findings

The experiments provide several preliminary findings.

1. Standardised MOT defect descriptions contain useful information for predicting predefined fault families.
2. Incorporating component category improved observed performance under both Logistic Regression and LinearSVC.
3. Component-aware Logistic Regression achieved the highest macro-F1 in the cross-validation comparison.
4. LinearSVC improved the text-only Logistic Regression result, but did not outperform component-aware Logistic Regression.
5. Classification remained challenging for fault families with few distinct descriptions.
6. The observed component-aware improvement was not established as statistically significant.

## 9. Limitations

Several limitations must be considered when interpreting these findings.

### Limited unique descriptions

Although the dataset contains over one million sampled defect records, the primary classification experiment contains only 72 unique training descriptions and 41 unique held-out descriptions.

Repeated records do not provide equivalent information to additional independent language examples.

### Class imbalance

The fault-family distribution is uneven. Some families have only one or two unique descriptions, limiting the model's ability to learn meaningful distinctions.

### Restricted cross-validation coverage

Cross-validation covered 20 of the 34 eligible families. Fourteen families had only one training description and could not participate in this evaluation.

### Component information

Component category is derived from the DVSA inspection taxonomy. Its use introduces structured context that would need to be available independently at prediction time in any practical deployment.

### Difference between MOT defects and driver symptoms

DVSA MOT defect descriptions represent standardised inspection findings. They are not equivalent to natural-language descriptions submitted by drivers.

Consequently, these experiments cannot establish the accuracy of direct driver-symptom diagnosis.

### Statistical uncertainty

The evaluation datasets are small, and per-family scores can change substantially following individual prediction errors. Further independent evaluation is needed.

## 10. Provisional model selection

Component-aware Logistic Regression is selected as the provisional candidate for further investigation because it achieved the highest observed macro-F1 in the cross-validation comparison.

This selection is provisional rather than a claim of established superiority.

Further validation is required before using the model for vehicle fault recommendations.

The original held-out evaluation and cross-validation results should remain separate when reporting performance.

## 11. Conclusion

The initial experiments demonstrate that machine-learning approaches can classify some standardised MOT defect descriptions into predefined fault families.

The inclusion of component category improved observed classification performance, although the available evidence does not establish a statistically significant improvement.

The results also highlight the limitations of the available dataset, particularly its small number of unique descriptions and uneven distribution across fault families.

Further work should investigate the reliability of the selected model and the separate challenge of interpreting driver-reported symptoms.
