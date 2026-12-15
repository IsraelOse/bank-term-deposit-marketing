# Bank Term Deposit Marketing: Predictive and Prescriptive Analytics

**Course:** DAMO-611 — Financial Analytics  
**Project:** Final Group Project  
**Prepared by:** Group 2 
 

## Project overview

This project investigates how customer financial characteristics and historical marketing information can improve term deposit subscription prediction and help a bank prioritize outreach when campaign resources are limited. Using the **UCI Bank Marketing** dataset, we integrate SQL-based data preparation, statistical hypothesis testing, Python-based machine learning, and business-focused visualization.

The analysis follows a continuous descriptive → predictive → prescriptive workflow. **Part 1** establishes a reproducible data pipeline and investigates historical subscription patterns. **Part 2** develops and compares predictive models, tests their performance against a baseline, and evaluates customer targeting at fixed campaign capacities.

### Research question

> To what extent can customer financial characteristics and historical marketing data improve term deposit subscription predictions and support optimal customer targeting under limited campaign resources?

### Project objectives

- Profile the source data, assess data quality, and document a reproducible MySQL/Python workflow.
- Explore financial and campaign-history differences in historical subscription outcomes.
- Define and test explicit statistical parameters for the research hypotheses.
- Train, compare, and tune leakage-aware predictive models against a majority-class baseline.
- Evaluate the ranking of potential subscribers at 10%, 20%, and 30% contact capacities.
- Translate the statistical findings into practical, appropriately qualified marketing recommendations.

## Data source and scope

The primary source is the **UCI Machine Learning Repository — Bank Marketing** dataset (`bank-full.csv`; DOI: [10.24432/C5K306](https://doi.org/10.24432/C5K306)). It contains **45,211 campaign observations** and **5,289 recorded term deposit subscriptions** (11.70%). The target variable is `y` (`yes` or `no`), represented by `subscription_flag` (1 or 0) in the prepared analysis tables.

The unit of analysis is a **campaign observation**, not a verified unique customer. The available records do not contain complete contact dates, realized marketing costs, or term deposit values. Results are therefore interpreted as historical associations and retrospective predictive/targeting performance, **not causal effects or demonstrated profit improvements**. No second independent financial dataset has been merged into this study.

For initial *pre-call* targeting, information unavailable at the time of customer selection—especially the completed call's `duration` and final current-campaign `campaign` count—is excluded from the predictive inputs. These fields may still be considered in historical descriptive analysis where clearly labeled.

## Research hypotheses

| ID | Parameter and hypothesis focus | Null hypothesis | Alternative hypothesis |
|---|---|---|---|
| H1 | Difference between subscription proportions for customers with neither loan and those with both loan types | δ_F = 0 | δ_F ≠ 0 |
| H2 | Difference between subscription proportions for customers with previous campaign success and all other prior outcomes | δ_P ≤ 0 | δ_P > 0 |
| H3 | Accuracy of the selected predictive model minus accuracy of the always-no baseline | Δ_A ≤ 0 | Δ_A > 0 |
| H4 | Subscriber lift among the top-ranked 20% compared with random targeting | L_20 ≤ 1 | L_20 > 1 |

Part 1 explores H1 and H2 through descriptive and association analyses. Part 2 tests explicitly specified population-proportion contrasts, evaluates predictive accuracy with an **exact paired McNemar/binomial comparison**, and evaluates targeting enrichment using an **exact hypergeometric test**. Confidence intervals and multiplicity-adjusted findings are reported in the notebooks and final report. The H1/H2 tests use the same historical observations as Part 1; they are not independent replication.

## Key results

- **Financial history (H1):** The historical subscription rate was approximately **18.22%** for records with neither loan, compared with **6.07%** for records with both loan types—a difference of **12.15 percentage points**.
- **Previous campaign outcome (H2):** Records marked as previous-campaign success had a **64.73%** subscription rate, compared with approximately **9.87%** for all other previous-outcome categories combined.
- **Predictive performance (H3):** On the 9,043-record holdout partition, the selected tuned Gradient Boosting model achieved approximately **89.55% accuracy** and **0.408 Average Precision**, compared with **88.30% accuracy** for the always-no baseline. The primary comparison uses a fixed 0.50 classification threshold.
- **Targeting performance (H4):** Selecting the top **20%** of holdout observations (1,809 records) captured **565** historical subscribers, compared with approximately **212** expected under random selection—**Lift@20% ≈ 2.67**.

These are **retrospective results on historical records**, not measured increases in subscriptions or revenue caused by outreach. Additional caveats about repeated holdout examination, missing business costs, observational data, and fairness are described in the final report.

## Project files

Keep the source dataset and the following analysis files in the **same working directory** so the relative paths in the notebooks work without modification:

| File | Purpose |
|---|---|
| `Bank_Marketing_Part1_Final.ipynb` | Data acquisition, MySQL loading, quality checks, statistical exploration, and descriptive charts |
| `Bank_Marketing_Part2_Final.ipynb` | Formal H1–H4 tests, model development, tuning, evaluation, interpretation, and targeting |
| `bank-full.csv` | Unmodified original UCI dataset |
| `.env.example` | Public MySQL configuration template; **does not contain real credentials** |
| `requirements.txt` | Python dependencies used by both notebooks |
| `part2_sql_reference.sql` | Supporting MySQL query reference |
| `verify_part1_outputs.py` | Independent verification of Part 1 exports and, when configured, MySQL reconciliation |
| `verify_part2_outputs.py` | Independent verification of Part 2 outputs, predictions, and targeting calculations |
| `Bank_Term_Deposit_Final_Integrated_Report.pdf` | Integrated written research report |
| `Bank_Term_Deposit_Final_Integrated_Report.docx` | Editable version of the report |

The project may also include the finalized Tableau packaged workbook (`.twbx`), presentation slides (`.pptx`), and a recording/link when those group deliverables are completed. The **individual contribution essay is submitted separately by each group member**.

**Generated outputs:** The notebooks create reusable files in the working directory, including `bank_marketing_tableau.csv`, `bank_marketing_precall.csv`, `part1_parameter_contrasts.csv`, `part2_model_test_predictions.csv`, `part2_validation_model_comparison.csv`, `part2_budget_scenarios.csv`, `part2_hypothesis_results.csv`, model artifacts, quality-gate files, and numbered chart images. These are outputs, not independent source datasets.

## Environment setup

**Requirements:** Python 3.10+ (recommended), Jupyter support in VS Code or a similar notebook environment, and **MySQL 8+ for Part 1**. The Part 2 notebook can operate without a live MySQL connection using its local CSV fallback.

1. Open the folder containing the notebooks, `bank-full.csv`, scripts, and `requirements.txt`.
2. Install dependencies: `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to a new local file named `.env` and enter the MySQL connection settings. Ensure the MySQL user has the permissions necessary to create the database/tables if running Part 1 from the beginning.
4. Select the appropriate Python environment/kernel in VS Code.

The `.env` format is:

```ini
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=your_mysql_username
MYSQL_PASSWORD=your_mysql_password
MYSQL_DATABASE=bank_term_deposit
```

**Security:** Never upload the filled `.env`, passwords, `.venv` directories, cached credentials, or other secrets to the final submission. Submit `.env.example` instead.

## Reproducing the analysis

### Part 1 — collection, preparation, EDA, and visualization

1. Start MySQL and verify `.env` is configured.
2. Open `Bank_Marketing_Part1_Final.ipynb`.
3. Select **Restart Kernel and Run All Cells**.
4. Inspect the SQL row-count checks, the prepared tables, statistical results, and generated visualizations.
5. From the same working directory, run `python verify_part1_outputs.py`.

**Important:** Part 1 requires the MySQL workflow and can replace previously created `bank_marketing_raw` and `bank_marketing_tableau` tables, as well as regenerated local outputs. Back up any existing versions before rerunning it. Part 1 is **not** silently converted to a CSV-only workflow when MySQL is unavailable.

### Part 2 — modelling, tuning, evaluation, and targeting

1. Open `Bank_Marketing_Part2_Final.ipynb` in the **same working directory**.
2. Select **Restart Kernel and Run All Cells**. Model fitting and cross-validation may take longer than descriptive analysis.
3. Review the original-model validation results, hyperparameter-search output, final holdout metrics, H3/H4 decisions, and budget scenarios.
4. Run `python verify_part2_outputs.py`.

**Source precedence for Part 2:**

1. Load the existing MySQL `bank_marketing_raw` and `bank_marketing_tableau` tables using `.env`.
2. If MySQL is unavailable, load the original local file using `pd.read_csv("bank-full.csv", sep=";")` and validate its schema/outcomes.
3. If neither source is available, use a validated `bank_marketing_tableau.csv` or `bank_marketing_precall.csv` from Part 1, if it contains all required fields.

Part 2 always exports its result files to CSV, even if MySQL publishing is unavailable. The final refined Part 2 notebook should be run completely in the submission environment; its computationally expensive tuning stage was not completed in the most recent isolated verification session.

## Analytical methods and software

- **Data engineering and validation:** Python, pandas, NumPy, SQLAlchemy, PyMySQL, MySQL, deterministic record identifiers, source/schema/row-count checks.
- **Descriptive and statistical analysis:** summary statistics, frequency tables, grouped conversion rates, Pearson/Spearman-style association assessment where appropriate, chi-square association tests, Mann–Whitney U, two-proportion z-tests, confidence intervals, and multiple-testing adjustments.
- **Transformations:** signed-log transformation for skewed balance values, plus categorical encoding and feature engineering performed inside modelling pipelines to reduce leakage.
- **Prediction:** majority-class baseline, penalized Logistic Regression, Random Forest, Gradient Boosting, training-only hyperparameter search, and validation-based model selection.
- **Evaluation:** accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, Average Precision, Brier score, confusion matrices, calibration, and paired accuracy testing.
- **Prescriptive targeting:** top-ranked 10%, 20%, and 30% selection scenarios; Precision@K, Recall@K, Lift@K, and random-selection benchmarks.
- **Visualization:** Python/Matplotlib charts and Tableau, with statistical effect estimates and operational comparisons presented separately.

## Tableau integration

The final Tableau workbook can use the following exports without manually recreating model calculations:

- `bank_marketing_tableau.csv` — historical customer/campaign patterns and descriptive dashboards.
- `part2_model_test_predictions.csv` — record-level actual outcomes, predicted probabilities, ranks, and targeting flags.
- `part2_validation_model_comparison.csv` — original-versus-tuned validation performance.
- `part2_holdout_metrics.csv` — selected model and baseline holdout metrics.
- `part2_budget_scenarios.csv` — 10%, 20%, and 30% contact-budget comparisons.
- `part2_hypothesis_results.csv` — compact H1–H4 test results.

**Data modelling caution:** Summary tables and record-level tables have different grains. They should be placed on separate Tableau data sources or related carefully so aggregate figures are not multiplied by joins.

## Interpretation, limitations, and reproducibility notes

The study supports historical associations, predictive discrimination, and retrospective targeting efficiency; it does not identify causal effects or demonstrate realized campaign revenue. The UCI observations may not correspond to unique customers, some campaign fields are unavailable before contact, and no verified cost/profit data are supplied. Hyperparameter tuning and threshold selection use development data; performance claims should be qualified because earlier development cycles examined the same holdout sample. Fairness and stability should be reviewed before operational deployment.

For full methodological details, numbered hypothesis tables, citations, charts, and business recommendations, see **`Bank_Term_Deposit_Final_Integrated_Report.pdf`**.

## Data citation

Moro, S., Rita, P., & Cortez, P. (2014). *Bank Marketing* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306

The final report includes the peer-reviewed literature used to motivate the statistical and machine-learning approaches.
