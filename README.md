# ⚡ Machine Learning-Based Energy Consumption Prediction and Optimization

A machine learning project that predicts server power consumption from hardware and workload-related information, then investigates energy-aware workload allocation through simulation. Multiple regression models are compared, the selected model is explained using SHAP, and different scheduling strategies are evaluated under CPU and RAM capacity constraints.

---
## 📑 Table of Contents

| # | Section |
|---:|---|
| 1 | [Objectives](#-objectives) |
| 2 | [Dataset](#-dataset) |
| 3 | [Data Preprocessing](#-data-preprocessing) |
| 4 | [Methodology Overview](#-methodology-overview) |
| 5 | [Models Compared](#-models-compared) |
| 6 | [Explainable AI: SHAP](#-explainable-ai-shap) |
| 7 | [Energy-Aware Workload Allocation](#-energy-aware-workload-allocation) |
| 8 | [Technologies Used](#-technologies-used) |
| 9 | [Setup](#-setup) |
| 10 | [Run](#-run) |
| 11 | [Key Findings](#-key-findings) |
| 12 | [Limitations and Future Improvements](#-limitations-and-future-improvements) |
| 13 | [License](#-license) |
| 14 | [Contact](#-contact) |

---

## 🎯 Objectives

The main objectives of this project are to:

1. Analyze server monitoring data and identify factors related to power consumption.
2. Prepare server resource and time-based features for machine learning.
3. Train and compare multiple regression models to predict server power consumption.
4. Select the best-performing model using validation results and evaluate it on unseen test data.
5. Use SHAP to explain the features that influence the selected model's predictions.
6. Investigate energy-aware workload allocation by comparing different scheduling strategies.
7. Evaluate estimated energy consumption and CPU/RAM capacity constraints under different workload conditions.

---

## 📂 Dataset

This project uses the `dataset2_combined.csv` dataset, which contains server monitoring information and power consumption measurements.

**Dataset source:** [Zenodo — Dataset Record 10069402](https://zenodo.org/records/10069402)  
**Dataset file used in this project:** `dataset2_combined.csv`  
**Sampling interval:** 10 minutes

The Zenodo record contains two combined CSV files. This project uses **`dataset2_combined.csv`** (184.2 MB), not `dataset1_combined.csv`. Download the correct file from the record linked above before running the notebook.

### Dataset Overview

| Description | Details |
|---|---:|
| Original records | 1,281,024 |
| Original columns | 13 |
| Original servers | 64 |
| Final records after preprocessing | 1,103,432 |
| Servers after preprocessing | 63 |
| Original time coverage | February 1, 2019 – June 20, 2019 |

The dataset includes server identifiers, timestamps, CPU information, memory usage, network traffic, running virtual machines, and power consumption.

### Target Variable

The target variable is **`Power`**, measured in Watts (W).

### Predictor Features

A total of 16 predictor features are used:

| Category | Features |
|---|---|
| CPU and temperature | `CPU_Load`, `CPU1_Temperature`, `CPU2_Temperature`, `CPU_cores`, `CPU_cores_used` |
| Memory | `Ram`, `Ram_Used`, `RAM_Utilization_Percent` |
| Network and workload | `Network_RX`, `Network_TX`, `No_Of_Running_vms` |
| Time-based | `Time_of_Day_Sin`, `Time_of_Day_Cos`, `Day_of_Week_Sin`, `Day_of_Week_Cos` |
| Derived CPU feature | `CPU_Core_Utilization_Percent` |

The `Series` and `Time` columns are retained for server and time tracking but are not used as model predictors.

---

## 🧹 Data Preprocessing

The following preprocessing steps are performed in the notebook:

1. Load and inspect the original dataset, including data types, missing values, duplicate records, and power consumption distribution.
2. Group repeated server-timestamp records and calculate the mean of their numerical values.
3. Remove records with missing target values (`Power`).
4. Create cyclical time features for the time of day and day of the week.
5. Calculate RAM and CPU core utilization percentages.
6. Split the data chronologically into training, validation, and testing sets.
7. Impute missing predictor values using server-specific training medians, with global training medians as a fallback.
8. Apply `StandardScaler` using training data only, then transform the validation and testing data.

### Chronological Data Split

The split is based on unique timestamps to preserve the time order and avoid randomly mixing future observations into earlier periods.

| Dataset | Records | Split |
|---|---:|---:|
| Training | 773,911 | 70% of unique timestamps |
| Validation | 171,185 | 15% of unique timestamps |
| Testing | 158,336 | 15% of unique timestamps |
| **Total** | **1,103,432** | **100%** |

The training period ends on May 11, 2019. The validation period ends on May 31, 2019, and the testing period follows it chronologically.

---

## 🔬 Methodology Overview

```text
                  Server Monitoring Dataset
                            │
                            ▼
                    Dataset Exploration
                            │
                            ▼
                     Data Preprocessing
          (Cleaning, Imputation, Feature Engineering)
                            │
                            ▼
                 Chronological Data Splitting
                  (70% / 15% / 15%)
                            │
                            ▼
                   Machine Learning Models
                            │
       ┌────────────────────┼────────────────────┐
       ▼                    ▼                    ▼
 Linear Regression    Decision Tree        Random Forest
       │                    │                    │
       └────────────────────┼────────────────────┘
                            │
             ┌──────────────┴──────────────┐
             ▼                             ▼
          XGBoost                    MLP Regressor
             │                             │
             └──────────────┬──────────────┘
                            ▼
                   Model Evaluation
                (MAE, RMSE, and R² Score)
                            │
                            ▼
                    Best Model: XGBoost
                            │
              ┌─────────────┴─────────────┐
              ▼                           ▼
          SHAP Analysis             Test Evaluation
              │                           │
              └─────────────┬─────────────┘
                            ▼
               Energy-Aware Workload Allocation
                            │
                            ▼
                 Scheduling Strategy Comparison
                            │
                            ▼
               Energy and Resource Evaluation
```

---

## 🤖 Models Compared

Five regression models are trained and evaluated using the same target variable (`Power`).

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor
4. XGBoost Regressor
5. MLP Regressor

### Validation Performance

The following table shows the validation results recorded in the notebook.

| Model | MAE (W) | RMSE (W) | R² Score |
|---|---:|---:|---:|
| Linear Regression | 25.3918 | 32.8998 | 0.9323 |
| Decision Tree Regressor | 19.8759 | 27.3307 | 0.9533 |
| Random Forest Regressor | 18.5198 | 25.6206 | 0.9589 |
| **XGBoost Regressor** | **17.1937** | **24.0886** | **0.9637** |
| MLP Regressor | 21.9755 | 31.0691 | 0.9396 |

XGBoost achieved the lowest validation MAE and RMSE and the highest validation R² score. It was therefore selected for final testing.

### Final Testing Performance: XGBoost

The selected model was evaluated on the previously untouched testing dataset.

| Evaluation Metric | Validation | Testing |
|---|---:|---:|
| MAE (W) | 17.1937 | **14.0525** |
| RMSE (W) | 24.0886 | **18.6391** |
| R² Score | 0.9637 | **0.9780** |

The test R² score of **0.9780** means that the model explains approximately **97.80%** of the variation in the test-set power consumption values.

### XGBoost Configuration

The XGBoost model uses the following main parameters:

```python
XGBRegressor(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1,
    objective="reg:squarederror",
    eval_metric="rmse",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)
```

---

## 🧠 Explainable AI: SHAP

SHAP (SHapley Additive exPlanations) is used to understand how input features influence the XGBoost model's predictions.

The three most influential features identified by the mean absolute SHAP values are:

| Rank | Feature | Mean Absolute SHAP Value |
|---:|---|---:|
| 1 | `CPU2_Temperature` | 55.17 |
| 2 | `CPU_Load` | 43.67 |
| 3 | `CPU1_Temperature` | 25.28 |

The notebook also includes SHAP summary visualizations and a waterfall plot explaining an individual prediction. These results help show how CPU temperature and CPU load contribute to the model's power predictions.

---

## ⚙️ Energy-Aware Workload Allocation

After selecting the XGBoost model, the project investigates workload allocation across **56 available servers** using **659 simulated VM-equivalent workloads**.

Four scheduling strategies are compared:

1. Existing Allocation
2. Round Robin
3. First Fit Decreasing (FFD)
4. XGBoost Energy-Aware Scheduling

The scheduling simulation applies maximum CPU and RAM utilization limits of **80%**.

### Scheduling Comparison: High Workload

| Scheduling Strategy | Active Servers | Inactive Servers | Predicted Power (W) |
|---|---:|---:|---:|
| Existing Allocation | 46 | 10 | 31,575.578 |
| Round Robin | 56 | 0 | 31,655.471 |
| First Fit Decreasing | 25 | 31 | 31,173.938 |
| **XGBoost Energy-Aware** | **53** | **3** | **30,985.104** |

### Estimated Energy Consumption: High Workload

Energy is estimated using the dataset's 10-minute sampling interval.

| Scheduling Strategy | Estimated Energy (Wh) | Estimated Reduction |
|---|---:|---:|
| Existing Allocation | 5,262.596 | 0.000% |
| Round Robin | 5,275.912 | -0.253% |
| First Fit Decreasing | 5,195.656 | 1.272% |
| **XGBoost Energy-Aware** | **5,164.184** | **1.870%** |

Under the high-workload condition, XGBoost Energy-Aware Scheduling produced the lowest estimated energy consumption. Its estimated reduction was **98.412 Wh (1.870%)** compared with the model-predicted Existing Allocation baseline.

### Workload Condition Testing

Three hypothetical workload conditions are tested by scaling the CPU and RAM demand of the 659 workloads:

- Low workload: 50% demand
- Medium workload: 75% demand
- High workload: 100% demand

The estimated energy reductions compared with the corresponding model-predicted Existing Allocation baselines are:

| Workload Condition | Round Robin | First Fit Decreasing | XGBoost Energy-Aware |
|---|---:|---:|---:|
| Low | -0.137% | 0.919% | **1.028%** |
| Medium | -0.173% | 1.210% | **1.620%** |
| High | -0.253% | 1.272% | **1.870%** |

All four strategies successfully allocated all 659 workloads under the three workload conditions. The notebook reported zero CPU capacity violations, zero RAM capacity violations, and zero duplicate assignments.

---

## 🛠️ Technologies Used

- Python
- Jupyter Notebook / Kaggle Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- SHAP

---

## ⚙️ Setup

### Dataset Setup

The notebook searches the Kaggle input directory for a file named exactly:

```text
dataset2_combined.csv
```

To run the notebook on Kaggle:

1. Open the notebook in Kaggle.
2. Add the dataset containing `dataset2_combined.csv` to the notebook.
3. Confirm that the file is available under `/kaggle/input/`.
4. Run the notebook cells in order.

**Dataset download:** [Download `dataset2_combined.csv` from Zenodo](https://zenodo.org/records/10069402)

For Kaggle execution, download the file from Zenodo and upload it as a Kaggle dataset or attach it to your notebook. Make sure the notebook's dataset path points to `dataset2_combined.csv`. For local execution, download the same file and update the dataset-loading path to its local location.

### Requirements

Install the main Python libraries with:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost shap
```

---

## ▶️ Run

1. Clone or download this repository.
2. Open the `.ipynb` file using Jupyter Notebook, JupyterLab, or Kaggle Notebook.
3. Attach or download `dataset2_combined.csv` as described above.
4. Update the CSV path if you are running outside Kaggle.
5. Run the notebook cells sequentially, from dataset exploration through final analysis.

---

## 📌 Key Findings

1. The cleaned dataset contains **1,103,432 records** from **63 servers**.
2. A total of **16 predictor features** are used to estimate server power consumption.
3. XGBoost achieved the best validation performance among the five evaluated regression models.
4. The selected XGBoost model achieved a test **R² score of 0.9780**, with an MAE of **14.0525 W** and RMSE of **18.6391 W**.
5. SHAP identified `CPU2_Temperature`, `CPU_Load`, and `CPU1_Temperature` as the three most influential features.
6. XGBoost Energy-Aware Scheduling achieved the lowest estimated energy consumption under low, medium, and high simulated workload conditions.
7. All tested scheduling strategies allocated the 659 workloads without exceeding the defined 80% CPU and RAM capacity limits.

---

## ⚠️ Limitations and Future Improvements

The workload experiments use simulated VM equivalent workloads based on estimated average CPU and RAM requirements. The dataset does not provide individual VM workload measurements. During simulated reallocation, some features such as CPU load and temperature were kept at their observed values rather than being recalculated from a validated server behavior model.

Energy consumption was estimated from predicted power over a 10-minute interval. Actual server power states, migration overhead, response time, throughput, and Service Level Agreement (SLA) performance were not physically measured. Therefore, the reported energy reductions should be interpreted as model-based simulation estimates, not guaranteed real world savings.

Future work will focus on testing additional machine learning models, improving workload allocation strategies, comparing energy savings under different workloads, and evaluating the results with more test scenarios.

---

## 🔐 License

This project is licensed under the [MIT License](./LICENSE).

---

## ✉️ Contact

For any questions or concerns, feel free to reach out by email at abdullahasan220618@gmail.com
