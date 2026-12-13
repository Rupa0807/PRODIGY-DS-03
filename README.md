# Prodigy InfoTech Task-3

Build a prediction model using a decision tree algorithm based on customer and campaign features to predict whether a customer will subscribe to a term deposit (`y`).
Dataset: `bank-full.csv` (semicolon-delimited, `;`)

## Dataset & Exploratory Data Analysis
* **Shape & Structure:** 45,211 rows and 17 columns (7 integer columns, 10 string/categorical columns).
* **Data Quality:** 0 missing values and 0 exact duplicate rows.
* **Target Distribution (`y`):** Imbalanced toward `"no"` (39,922 rows / 88.30%) vs. `"yes"` (5,289 rows / 11.70%).
* **Numerical Features (`age`, `balance`, `day`, `duration`, `campaign`, `pdays`, `previous`):**
  * `age`: ranges from 18 to 95 (mean ~40.94, median 39).
  * `balance`: right-skewed from -8,019 to 102,127 (mean ~1,362.27, median 448).
  * `duration`: ranges from 0 to 4,918 seconds (mean ~258.16, median 180) — dropped prior to modeling.
  * `pdays`: median of -1 (range -1 to 871), indicating most clients were not previously contacted.
* **Categorical Features (`job`, `marital`, `education`, `default`, `housing`, `loan`, `contact`, `month`, `poutcome`, `y`):** Inspected distributions and subscription outcome percentages across categories against `y`.

## Modeling & Evaluation 
1. **Train-Test Split:** Dropped `duration` and `y` from `X`, split 80% training (36,168 rows) and 20% testing (9,043 rows) with `stratify=y` and `random_state=42`.
2. **Preprocessing & Pipeline:** Applied `OneHotEncoder(handle_unknown='ignore')` to categorical columns via `ColumnTransformer`, paired with `DecisionTreeClassifier(criterion='gini', max_depth=5, random_state=42)` in a scikit-learn `Pipeline`.
3. **Evaluation & Visualization:** Evaluated accuracy, confusion matrix, and precision/recall/F1 classification report, plotted the decision tree, and visualized the top 15 feature importances.

KEY INSIGHTS:<p></p>
1. The target variable `y` is heavily imbalanced (88.30% `"no"` vs. 11.70% `"yes"`), making stratified splitting and precision/recall/F1 evaluation important alongside accuracy.<br>
2. Account `balance` and call `duration` are strongly right-skewed with wide ranges and high-value outliers, while `pdays` has a median of `-1` for most records.<br>
3. `duration` is excluded from `X` before training the decision tree classifier, and categorical features are one-hot encoded inside a pipeline with `max_depth=5` and `criterion='gini'`.
