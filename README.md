# CSCI3052U - Predicting Mortgage Application Outcomes

## Project Summary

We use four application features to predict recorded mortgage approvals and denials in Nevada, training on 2007 HMDA applications, selecting settings on 2008 applications, and testing on 2009 applications. We compare a majority-class benchmark, k-nearest neighbours (kNN), L2-regularized logistic regression, a single decision tree, and bagged decision trees. Bagged trees had the highest observed test ROC-AUC (0.6424 versus 0.5000 for the majority benchmark), while kNN detected the most denials (11.72%).

## Environment Setup

The project experiments used a Google Colab CPU runtime with Python 3, pandas, NumPy, scikit-learn, and Matplotlib. Open the final notebook and select **Runtime → Change runtime type → CPU**. [Open the Milestone 5 notebook in Colab](https://colab.research.google.com/github/clin0603/csci3052u-group-project/blob/main/Milestone_5_Final_Experiments.ipynb)

The notebook uses the packages available in the Colab runtime. To check the Python version for your session, run `!python --version` in a Colab code cell. If a dependency is missing, run this in a code cell before running the experiments.

```python
%pip install pandas numpy scikit-learn matplotlib
```

## Data Setup

The source is the CFPB's publicly available historical HMDA data for Nevada. The project's data memo records no specific license for the source. [CFPB historic HMDA data](https://www.consumerfinance.gov/data-research/hmda/historic-data/)

Run the notebook's **Data Source** code cell to download the three sampled CSV files into `Random_Mortgage_Data/` in the Colab session. **Run all** runs this cell automatically.

We used a random sample of 40,000 Nevada HMDA records per year before filtering. HMDA action codes 1 (loan originated) and 2 (approved but not accepted) were grouped as **approved**. Code 3 was labelled **denied**. Other action codes were excluded.

| Split | Input file in `Random_Mortgage_Data/` | Records after filtering |
| --- | --- | ---: |
| 2007 training | `Random_Mortgage_Data07.csv` | 26,486 |
| 2008 validation | `Random_Mortgage_Data08.csv` | 27,604 |
| 2009 test | `Random_Mortgage_Data09.csv` | 24,470 |

All trained models use loan amount, applicant income, loan type, and loan purpose. We fit imputation, numeric scaling, and one-hot encoding using the training data. We select hyperparameters by validation ROC-AUC and reserve the 2009 data for the main test comparison.

## Main Result Regeneration

In the final notebook, select **Runtime → Run all**. Colab downloads the data, fits and evaluates the models, and runs the paired bootstrap. Allow a few minutes for the full run. Timing varies with the assigned CPU and download speed.

The main stochastic model fits use seed **42**, the five bagged-tree refits use seeds **42–46**, and the **1,000** paired test resamples use seed **42**. The yearly split and sampled CSVs are fixed.

The notebook displays the five-model table by combining `results/random/model_comparison.csv` (majority, kNN, and logistic regression) with `results/random/tree_comparison.csv` (single and bagged trees). It writes the test ROC figure to `results/random/test_roc.png` and the five-model error figure to `results/random/classification_errors_all_models.png`.

To regenerate the final report's ROC-AUC comparison figure, add a code cell below the notebook's final bootstrap cell and run the following Python code.

```python
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

results = Path("results/random")
summary = pd.read_csv(results / "bootstrap_test_summary.csv")
auc = summary["test_roc_auc"]
fig, ax = plt.subplots(figsize=(6.5, 3.35), layout="constrained")
ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
ax.errorbar(
    auc,
    summary["model"],
    xerr=[auc - summary["roc_auc_ci_lower"], summary["roc_auc_ci_upper"] - auc],
    fmt="o",
    capsize=4,
    color="#234F79",
)
ax.invert_yaxis()
ax.set(xlabel="2009 test ROC-AUC", xlim=(0.48, 0.68))
fig.savefig(results / "test_auc_with_intervals.png", dpi=240)
plt.show()
```

### Saved and regenerated outputs

The repository includes the [saved Milestone 5 CSV outputs](milestone_5_csv_outputs/). You can open them directly on GitHub. Running the final notebook generates fresh outputs in `results/random/`, as listed below.

| Output in `results/random/` | Contents |
| --- | --- |
| `data_audit.csv` | Yearly counts before and after filtering |
| `validation_search.csv` | Candidate settings and validation ROC-AUC |
| `model_comparison.csv`, `tree_comparison.csv` | Main test metrics |
| `test_roc.png` | Test ROC curves for kNN and logistic regression |
| `classification_errors_all_models.png` | Default-rule classification error rates for all five models |
| `test_auc_with_intervals.png` | Final report ROC-AUC figure from the Colab code cell above |
| `threshold_comparison.csv`, `loan_purpose_errors.csv` | Cutoff comparison and denial recall by loan purpose |
| `bagged_tree_seed_runs.csv` | Test scores and training times for the five bagged-tree refits |
| `bootstrap_test_predictions.csv` | Saved test predictions used for paired resampling |
| `bootstrap_test_summary.csv`, `bootstrap_paired_auc_differences.csv` | Bootstrap intervals for test scores and paired comparisons |

## Expected Output

| Model | Selected setting | 2009 ROC-AUC | Accuracy | Denial recall |
| --- | --- | ---: | ---: | ---: |
| Majority baseline | Predict approval for every application | 0.5000 | 74.29% | 0.00% |
| k-nearest neighbours | 101 neighbours | 0.6413 | 74.72% | **11.72%** |
| Logistic regression | L2 regularization, C = 0.1 | 0.6411 | 74.31% | 0.17% |
| Single decision tree | Maximum depth 5 | 0.6232 | 74.21% | 7.95% |
| Bagged decision trees | 100 trees, maximum depth 5 | **0.6424** | **74.84%** | 11.24% |

ROC-AUC measures how well a model ranks applications across thresholds. Denial recall is the share of recorded denials correctly identified under the default prediction rule. Bagged trees had the highest observed test ROC-AUC, and kNN caught the most denials. The paired bootstrap intervals for the ROC-AUC differences between bagged trees and each of kNN and logistic regression included zero.

The five bagged-tree refits should yield a mean test ROC-AUC of **0.6418** with a sample standard deviation of **0.0007**. Denial recall was low across all models. These results describe historical decisions in one state and one test year.
