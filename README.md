# Customer Segmentation and Churn Prediction for an Online Retailer

**Business question:** A UK online gift retailer has a limited marketing budget. Which customers are most valuable, which are at risk of leaving, and where should marketing effort go?

**Notebook:** `customer_segmentation_churn.ipynb` (Python, Pandas, scikit-learn, Matplotlib; runs in Google Colab)

## Dataset
UCI Online Retail dataset: 541,909 transaction lines, 1 Dec 2010 to 9 Dec 2011. After cleaning: 392,692 rows, 4,338 customers, about 8.89M in revenue (currency not stated in the data).

## Method
1. **Cleaning:** removed rows with no CustomerID (135,080), cancelled invoices (9,288), zero or negative quantity or price (10,624 and 2,517), and exact duplicates (5,268).
2. **RFM analysis:** Recency, Frequency and Monetary value per customer.
3. **Segmentation:** K-means (k = 4) on log-transformed, standardised RFM values. I compared k = 2 to 7 using inertia and silhouette score.
4. **Churn prediction:** logistic regression and random forest. Features use behaviour before a cutoff 90 days before the end of the data; a customer is "churned" if they made no purchase after the cutoff. Compared against a majority-class baseline and checked with 5-fold cross-validation.

## Key findings
- **Revenue is concentrated.** The top 10% of customers generate 61.4% of revenue.
- **Four segments:**

| Segment | Share of customers | Share of revenue | Typical customer |
|---|---|---|---|
| Champions | 16.4% | 64.9% | bought 8 days ago, 10 orders, about 3,700 spent |
| Regulars (cooling) | 26.9% | 23.6% | bought 57 days ago, 4 orders, about 1,345 spent |
| Recent, low spend | 19.3% | 5.2% | bought 17 days ago, 2 orders, about 480 spent |
| Lapsed one-timers | 37.4% | 6.2% | bought 174 days ago, 1 order, about 296 spent |

- **Churn model:** 43% of customers churned. Baseline accuracy is 57%. Logistic regression reached 66.9% accuracy (random forest 64.5%). Cross-validated AUROC for logistic regression is 0.736 (+/- 0.019).

## Recommendation
1. Protect the Champions: 16% of customers bring in about 65% of revenue.
2. Re-engage the Regulars before they lapse, using the churn model to rank who to contact first.
3. Spend little on lapsed one-timers: 37% of customers but about 6% of revenue.

This is a direction, not a forecast, because the dataset has no cost or margin data.

## Limitations
- About 25% of rows had no CustomerID and were excluded.
- The data covers only about 12 months, so seasonality and long-term behaviour are not captured.
- "Churn" means no purchase in the last 90 days, so infrequent buyers can be mislabelled.
- Segments overlap (silhouette about 0.34), so the boundaries are approximate.
- The churn model is useful for ranking customers but is not accurate enough to treat any single prediction as certain.

## How to run
Open the notebook in Google Colab and choose Runtime, then Run all. The data is downloaded automatically with the `ucimlrepo` package.
