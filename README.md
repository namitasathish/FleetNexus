<h1 align="center">Fleet Nexus</h1>

<p align="center">
  <b>Fleet Nexus tells a logistics platform which vendors are drifting towards a lapsed permit, licence or insurance policy, and why.</b><br>
  Best Paper, Data Learning (AI/ML/DL) track, IConSCEPT 2026.
</p>

<p align="center">
  <img src="docs/images/pipeline.png" alt="The Fleet Nexus pipeline: ingestion, features, model selection, prediction, and a planned serving stage" width="820">
</p>

## The problem

A truck vendor in India has to keep several documents valid at once: the registration
certificate, fitness certificate, insurance, permits, the pollution certificate and each driver's
licence. A platform with thousands of vendors usually finds out that one has lapsed when a trip is
cancelled or an inspection fails.

The signs are often there earlier, in late renewals, idle trucks and empty return trips, but they
sit in separate records.

Fleet Nexus brings those records together for one vendor at a time and turns them into a score, a
risk label and the reasons behind it.

## What it does

| | |
|---|---|
| **Vendor profile** | Reduces documents, drivers, trucks, trips and activity logs to twelve features per vendor |
| **Vendor Reliability Index (VRI)** | A 0–100 score from a fixed formula that an operations team can read directly |
| **Risk label (PCRS)** | The Predictive Compliance Risk Score: Reliable, Borderline or At-Risk |
| **Reasons** | SHAP values show which features pushed a vendor towards or away from At-Risk |
| **Model benchmark** | Sixteen models on one test split, fourteen of them repeated over 20 re-splits |
| **Stress tests** | How results change with more records and with noisier labels |

<p align="center">
  <img src="docs/images/model-comparison.png" alt="Weighted F1 of all sixteen models on the fixed test split and over 20 re-splits" width="400">
  <img src="docs/images/shap.png" alt="SHAP values for the At-Risk class, with the VRI score as the strongest feature" width="400">
</p>

## One vendor, start to finish

This is VND-0182, a simulated vendor from the study.

1. **The records.** It renews documents 25.95 days late on average, has 3 past lapses, and has a
   driver licence compliance rate of 0.278.
2. **The score.** Its document renewal sub-score falls to 0, and its VRI comes out at 35.68. The
   average for At-Risk vendors is 57.86.
3. **The label.** The model marks it At-Risk with a probability of 0.999.
4. **The reason.** The low VRI is the largest contribution to that label.

### How the VRI is worked out

| Sub-score | Weight | What it looks at |
|---|---|---|
| Document renewal | 0.30 | How late renewals are, and past lapses |
| Fleet availability | 0.20 | Share of trucks that are available |
| Driver compliance | 0.20 | Share of drivers with a valid licence |
| Trip completion | 0.20 | Trips completed against empty returns |
| Operations activity | 0.10 | Platform log entries in the last 7 days |

## Why it matters

**For an operations team:** a list of vendors to check first, with a reason for each, instead of a
surprise on the day of the trip.

**For a vendor:** a score made of parts that can be named, so it is clear what to fix.

**For researchers:** we found no published benchmark for three-class vendor document compliance.
This one reports how the ranking changes when the data are split again, not only the best result.

Fleet Nexus has only been tested on simulated vendors, so there is **no claim here about real
vendors or fewer cancelled trips**. The next step is to run the same 20-split protocol on real
records.

## How good are the predictions?

Measured on 1,000 synthetic vendor records with 10% injected label noise. The chosen model is a
class-weighted multilayer perceptron (MLP). Results we did not like are here too.

| Measure | Test split (150 vendors) | Average over 20 re-splits | In plain words |
|---|---|---|---|
| Weighted F1 | 0.8864, first of 16 | 0.839 | The test split was a lucky draw. The MLP came first on only 1 of the 20 re-splits |
| At-Risk Recall | 0.8333 (30 of 36) | 0.812 | Finds about four in five At-Risk vendors, level with the best model |
| ROC-AUC | 0.9383 | Not reported | Separates the three classes well on simulated data |

How it compares over the re-splits:

| Model | Weighted F1 | At-Risk Recall |
|---|---|---|
| SVM (RBF) | **0.855** | 0.811 |
| Random Forest | 0.843 | 0.769 |
| CatBoost | 0.841 | 0.797 |
| **MLP (class-weighted)** | 0.839 | **0.812** |
| LightGBM | 0.830 | 0.767 |
| XGBoost | 0.829 | 0.754 |
| 1D CNN | 0.780 | 0.636 |

- **Which model to use:** the SVM if you only want the highest Weighted F1. The MLP is a reasonable
  choice when missing an At-Risk vendor costs more than an extra review.
- **The VRI** added 0.99 points of Weighted F1 to XGBoost and nothing measurable to the MLP. Its
  value there is that people can read it.
- **Class weights** raised the MLP's At-Risk Recall by 2.08 points with no loss of Weighted F1.
- **The misses:** four of the six At-Risk vendors the MLP missed were Reliable vendors whose label
  had been changed by the injected noise.

## What makes it different

- **It checks its own headline result.** The best test score is shown next to the 20-split average
  that lowers it.
- **It shows its reasons.** Each prediction can be broken down feature by feature.
- **Its score is a formula, not a black box.** The same records always give the same VRI.
- **It puts missed vendors first.** At-Risk Recall is the main operational measure, because a
  missed At-Risk vendor costs more than an extra review.

## How it works

```mermaid
flowchart LR
    D[Documents, drivers,<br>trucks, trips,<br>activity logs] --> F[Eleven raw features<br>per vendor]
    F --> V[VRI, 0 to 100]
    F --> M[Class-weighted MLP]
    V --> M
    M --> P[Reliable, Borderline<br>or At-Risk]
    P --> S[SHAP: the features<br>behind the label]
    S -. planned .-> A[Risk dashboard and<br>alerts before expiry]
```

The MLP has two hidden layers (64 and 32 units) with dropout. The benchmark also covers Logistic
Regression, Random Forest, XGBoost, LightGBM, CatBoost, an RBF SVM, TabNet, FT-Transformer, 1D CNNs,
and hybrid, stacking and voting models.

## Limits

- **All the data are simulated.** Features were drawn from three vendor types, so rankings may
  change on real renewal behaviour.
- **The test set is small.** With 150 vendors, the 95% interval for At-Risk Recall runs from 0.681
  to 0.921.
- **The VRI weights were set by judgement,** not fitted to data. A strong sub-score can also hide a
  weak one.
- **There is no evidence yet of real lead time.** The 7, 15 and 30 day results partly reflect how
  those labels were built.
- **The prediction service is designed, not built.** That covers the `/predict-risk` endpoint, the
  risk dashboard and the alerts.

## Find out more

| If you want to | Read |
|---|---|
| Understand the method and every experiment | The paper, cited below |
| See the pipeline | [Pipeline figure](docs/images/pipeline.png) |
| See where the alert threshold sits | [Precision-recall curves](docs/images/precision-recall.png) |

**Paper:** N. Sathish and Gayathri Devi S, "Fleet Nexus: A Two-Phase Behavioural Machine Learning
Framework for Intelligent Compliance Risk Prediction in Logistics Vendor Networks," *2026
International Conference on Signal Processing, Computation, Electronics, Power and
Telecommunication (IConSCEPT)*, 2026.

**Authors:** Namita Sathish and Gayathri Devi S, School of Computer Science and Engineering, Vellore
Institute of Technology, Chennai.

Figures are from the paper, ©2026 IEEE.
