import os
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Segments & Churn Risk", page_icon="📊", layout="wide")

SEGMENT_ORDER = ["Champions", "Regulars (cooling)", "Recent, low spend", "Lapsed one-timers"]


@st.cache_data
def load_data():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "customers.csv")
    return pd.read_csv(path)


df = load_data()

st.title("Customer Segments & Churn Risk")
st.caption(
    "UK online gift retailer, UCI Online Retail dataset (Dec 2010 - Dec 2011). "
    "Segments come from RFM analysis and K-means; churn risk comes from a logistic regression model."
)

total_rev = df["Monetary"].sum()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", f"{len(df):,}")
c2.metric("Revenue (12 months)", f"{total_rev / 1e6:.2f}M")
champs = df[df["Segment_Name"] == "Champions"]
c3.metric("Champions' share of revenue", f"{champs['Monetary'].sum() / total_rev * 100:.1f}%")
c4.metric("Customers with risk ≥ 50%", f"{(df['Churn_Risk'] >= 0.5).sum():,}")

tab1, tab2, tab3, tab4 = st.tabs(["Segment overview", "Churn risk list", "What-if: win-back", "About & limitations"])

# ---------- Tab 1: segment overview ----------
with tab1:
    seg = (
        df.groupby("Segment_Name")
        .agg(
            Customers=("CustomerID", "count"),
            Revenue=("Monetary", "sum"),
            Median_Recency_days=("Recency", "median"),
            Median_Orders=("Frequency", "median"),
            Median_Spend=("Monetary", "median"),
            Avg_Churn_Risk=("Churn_Risk", "mean"),
        )
        .reindex(SEGMENT_ORDER)
    )
    seg["% of customers"] = seg["Customers"] / seg["Customers"].sum() * 100
    seg["% of revenue"] = seg["Revenue"] / seg["Revenue"].sum() * 100

    st.subheader("Share of customers vs share of revenue")
    st.bar_chart(seg[["% of customers", "% of revenue"]], height=380)
    st.write(
        f"**{seg.loc['Champions', '% of customers']:.1f}%** of customers (Champions) generate "
        f"**{seg.loc['Champions', '% of revenue']:.1f}%** of revenue, while "
        f"**{seg.loc['Lapsed one-timers', '% of customers']:.1f}%** of customers (lapsed one-timers) "
        f"generate only **{seg.loc['Lapsed one-timers', '% of revenue']:.1f}%**."
    )

    st.subheader("Segment profiles")
    show = seg.copy()
    show["Revenue"] = show["Revenue"].round(0)
    show = show.round(1)
    show["Avg_Churn_Risk"] = (seg["Avg_Churn_Risk"] * 100).round(0).astype(int).astype(str) + "%"
    st.dataframe(show, width="stretch")
    st.caption("Medians are used because a few very large customers pull averages up.")

# ---------- Tab 2: churn risk list ----------
with tab2:
    st.subheader("Customers most likely to leave")
    st.write(
        "Ranked by churn risk (estimated chance of no purchase in the next 90 days). "
        "Filter to focus on customers who are both at risk and worth keeping."
    )
    f1, f2, f3 = st.columns(3)
    chosen = f1.multiselect("Segments", SEGMENT_ORDER, default=["Champions", "Regulars (cooling)"])
    min_spend = f2.slider("Minimum total spend", 0, int(df["Monetary"].quantile(0.99)), 1000, step=100)
    top_n = f3.slider("Show top N customers", 10, 200, 50, step=10)

    sub = df[df["Segment_Name"].isin(chosen) & (df["Monetary"] >= min_spend)]
    sub = sub.sort_values("Churn_Risk", ascending=False).head(top_n)
    out = sub[["CustomerID", "Segment_Name", "Churn_Risk", "Recency", "Frequency", "Monetary"]].rename(
        columns={"Segment_Name": "Segment", "Recency": "Days since last order", "Frequency": "Orders", "Monetary": "Total spend"}
    )
    st.dataframe(out, width="stretch", hide_index=True)
    st.caption(f"{len(out)} customers shown, with total spend of {out['Total spend'].sum():,.0f}.")
    st.download_button(
        "Download this list (CSV)",
        out.to_csv(index=False).encode("utf-8"),
        file_name="at_risk_customers.csv",
        mime="text/csv",
    )

# ---------- Tab 3: what-if ----------
with tab3:
    st.subheader("What-if: how much revenue is at stake?")
    st.write(
        "A simple illustration, not a forecast. Pick a group of at-risk customers and a win-back rate."
    )
    w1, w2, w3 = st.columns(3)
    seg_pick = w1.multiselect("Segments to target", SEGMENT_ORDER, default=["Regulars (cooling)"], key="wi_seg")
    risk_cut = w2.slider("Treat customers as at risk when churn risk is at least", 0.3, 0.9, 0.5, step=0.05)
    rate = w3.slider("Share of them we keep who would otherwise leave (%)", 5, 50, 20, step=5)

    target = df[df["Segment_Name"].isin(seg_pick) & (df["Churn_Risk"] >= risk_cut)]
    if target.empty:
        st.warning("No customers match these settings. Try a lower risk threshold or add more segments.")
    spend = target["Monetary"].sum()
    kept = spend * rate / 100
    m1, m2, m3 = st.columns(3)
    m1.metric("At-risk customers targeted", f"{len(target):,}")
    m2.metric("Their spend over the last 12 months", f"{spend:,.0f}")
    m3.metric("Illustrative revenue retained", f"{kept:,.0f}")
    st.info(
        "How this is calculated: the last 12 months of spend by the targeted customers, multiplied by the "
        "share you keep. It assumes a future year looks like the past year, ignores campaign cost and "
        "profit margin (the dataset has neither), and is meant only to show the order of magnitude."
    )

# ---------- Tab 4: about ----------
with tab4:
    st.subheader("How it was built")
    st.markdown(
        """
- **Data:** UCI Online Retail dataset. After cleaning (removing rows with no customer ID, cancellations, invalid quantities or prices, and duplicates), 392,692 rows and 4,338 customers remained.
- **Segments:** RFM (Recency, Frequency, Monetary) values, log-transformed and standardised, grouped with K-means into 4 segments.
- **Churn model:** logistic regression using behaviour before a cutoff 90 days before the end of the data. Baseline accuracy was 57%; the model reached about 67% accuracy and a cross-validated AUROC of 0.74.
        """
    )
    st.subheader("Limitations")
    st.markdown(
        """
- About 25% of transactions had no customer ID and were excluded.
- The data covers only about 12 months, so seasonality and long-term behaviour are not captured.
- "Churn" means no purchase in 90 days, so infrequent buyers can be mislabelled.
- Segments overlap (silhouette about 0.34), so their boundaries are approximate.
- Risk scores are useful for ranking who to contact first, not as exact probabilities for any single customer.
- No cost or margin data, so profit impact cannot be estimated.
        """
    )
