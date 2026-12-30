# MIS444-Inventory-stockout-risk-


Predicting which products (SKUs) of an e-grocery are **at risk of running out of stock** with machine-learning classification models.

**Course:** MIS444 – Predictive Analytics in Business  
**Student:** Mohammad Raiyan Sarker (ID: 24204305), Section 01
## Business question
Can we tell which SKUs are at risk of a stockout using only supplier, demand and product information, without a live stock count, better than the simple rule "flag every SKU with a lead time of 7 days or more"?

## Approach
1. **Data collection:** 1,000 SKUs and 37 columns, a one-day snapshot (9 September 2025).
2. **Preprocessing:** converted Indonesian number formats, repaired 28 wrong stock quantities, checked missing values and duplicates, one-hot encoded categories, capped outliers (IQR).
3. **Target:** `Inventory_Status` turned into At Risk (Low Stock, Out of Stock) = 1 and Safe (In Stock, Expiring Soon) = 0.
4. **Leakage control:** the label equals *stock on hand ≤ reorder point* in all 1,000 rows, so those columns and everything calculated from them were removed.
5. **EDA and feature selection:** distributions, risk by lead time and category, correlation heatmap. Features correlated above 0.80 were dropped, then 6 features were kept by correlation and Random Forest importance.
6. **Models:** Logistic Regression, Decision Tree, Random Forest, SVM.
7. **Optimisation:** GridSearchCV with 5-fold stratified cross-validation, scored on F1.
8. **Evaluation:** 80/20 stratified test set, a simple-rule benchmark, and a stability check over 10 random splits.
9. **Business output:** a *Risk Radar* that labels each SKU Low / Medium / High.

## Key results
| Check (test set, 200 SKUs) | Tuned Random Forest | Simple rule |
|---|---|---|
| Accuracy | 88.5% | 88.0% |
| Precision | 81.0% | 80.5% |
| Recall | 69.4% | 67.3% |
| F1-score | 74.7% | 73.3% |
| ROC-AUC | 94.0% | 81.0% |

Over 10 random splits the model averages 73.0% F1 and 92.7% ROC-AUC. Its main gain over the rule is in **ranking** the SKUs, not in the yes/no label. In the test set, 86% of SKUs labelled High were really at risk, against 6% of those labelled Low. Supplier lead time is the main driver of risk.

## Repository contents
| File | Description |
|---|---|
| `Mohammad_Raiyan_Stockout_Risk_Project.ipynb` | The full project notebook (all outputs included) |
| `Inventory Management E-Grocery - InventoryData.csv` | The dataset |
| `README.md` | This file |

## How to run
1. Keep `InventoryData.csv` in the same folder as the notebook. On Google Colab, upload it to the session files.
2. Install the libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`.
3. Open the notebook in Jupyter or Colab and choose **Run All** (about 1–2 minutes).

## Data
Inventory Management E-Grocery (`InventoryData.csv`), Kaggle: (https://www.kaggle.com/datasets/mustofaahmad/inventory-management-grocery-industry/data)

## Limitations
- The label follows a fixed formula, so the data may be simulated.
- It is a one-day snapshot: it shows which SKUs are low now, not which will run out next week.
- Only 2 SKUs were really out of stock, so the model mostly predicts low stock.
- Lead time dominates. The other features add little.
- About 3 in 10 risky SKUs are missed at the default 50% cut-off.

## AI usage disclosure
An AI assistant (Claude) was used to write and run the code, and to draft the explanations and interpretations in the notebook and this README.
