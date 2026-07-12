"""
End-to-End Sales Forecasting & Demand Intelligence System
Streamlit Dashboard (Task 7)

Run locally with:
    streamlit run app.py

Pages:
    1. Sales Overview Dashboard
    2. Forecast Explorer
    3. Anomaly Report
    4. Product Demand Segments
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor

st.set_page_config(
    page_title="Sales Forecasting & Demand Intelligence",
    page_icon="📊",
    layout="wide",
)

RANDOM_STATE = 42
SEASON_CODE = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}


# ----------------------------------------------------------------------------
# Data loading & feature engineering (cached so it only runs once per session)
# ----------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("train.csv", encoding="latin1")
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d/%m/%Y")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d/%m/%Y")
    df["Order Year"] = df["Order Date"].dt.year
    df["Order Month"] = df["Order Date"].dt.month
    df["Order Quarter"] = df["Order Date"].dt.quarter
    df["Shipping Delay"] = (df["Ship Date"] - df["Order Date"]).dt.days
    return df


@st.cache_data
def get_monthly_series(_df, category=None, region=None):
    d = _df
    if category:
        d = d[d["Category"] == category]
    if region:
        d = d[d["Region"] == region]
    return d.set_index("Order Date").resample("MS")["Sales"].sum()


@st.cache_data
def get_weekly_series(_df):
    return _df.set_index("Order Date").resample("W")["Sales"].sum()


def make_xgb_features(series):
    fe = pd.DataFrame({"Sales": series})
    fe["Lag1"] = fe["Sales"].shift(1)
    fe["Lag2"] = fe["Sales"].shift(2)
    fe["Lag3"] = fe["Sales"].shift(3)
    fe["RollingMean3"] = fe["Sales"].shift(1).rolling(3).mean()
    fe["Month"] = fe.index.month
    fe["Quarter"] = fe.index.quarter
    fe["SeasonCode"] = fe["Month"].map(SEASON_CODE)
    return fe.dropna()


FEATURES = ["Lag1", "Lag2", "Lag3", "RollingMean3", "Month", "Quarter", "SeasonCode"]


@st.cache_data
def forecast_xgboost(series, horizon=3):
    """Recursive multi-step XGBoost forecast + backtest metrics on the last `horizon` months."""
    fe_full = make_xgb_features(series)

    # --- Backtest: train on all but last `horizon`, evaluate on held-out actuals ---
    train_fe = fe_full.iloc[:-horizon] if len(fe_full) > horizon else fe_full
    test_fe = fe_full.iloc[-horizon:]
    model_bt = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)
    model_bt.fit(train_fe[FEATURES], train_fe["Sales"])
    backtest_pred = model_bt.predict(test_fe[FEATURES])
    mae = mean_absolute_error(test_fe["Sales"], backtest_pred)
    rmse = np.sqrt(mean_squared_error(test_fe["Sales"], backtest_pred))

    # --- Full-data model for genuine future forecast ---
    model_full = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)
    model_full.fit(fe_full[FEATURES], fe_full["Sales"])

    history = series.copy()
    preds = []
    for _ in range(horizon):
        next_date = history.index[-1] + pd.DateOffset(months=1)
        lag1, lag2, lag3 = history.iloc[-1], history.iloc[-2], history.iloc[-3]
        roll3 = history.iloc[-3:].mean()
        month = next_date.month
        X_next = pd.DataFrame(
            [[lag1, lag2, lag3, roll3, month, next_date.quarter, SEASON_CODE[month]]],
            columns=FEATURES,
        )
        pred = model_full.predict(X_next)[0]
        preds.append(pred)
        history.loc[next_date] = pred

    future_index = pd.date_range(series.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")
    return pd.Series(preds, index=future_index), mae, rmse


@st.cache_data
def run_anomaly_detection(weekly_series):
    weekly_df = weekly_series.reset_index()
    weekly_df.columns = ["Week", "Sales"]

    iso = IsolationForest(contamination=0.05, random_state=RANDOM_STATE)
    weekly_df["is_anomaly_iso"] = iso.fit_predict(weekly_df[["Sales"]]) == -1

    roll_mean = weekly_df["Sales"].rolling(8, min_periods=3).mean()
    roll_std = weekly_df["Sales"].rolling(8, min_periods=3).std()
    weekly_df["zscore"] = (weekly_df["Sales"] - roll_mean) / roll_std
    weekly_df["is_anomaly_z"] = weekly_df["zscore"].abs() > 2

    weekly_df["is_anomaly_any"] = weekly_df["is_anomaly_iso"] | weekly_df["is_anomaly_z"]
    return weekly_df


@st.cache_data
def run_clustering(_df, k=4):
    d = _df.copy()
    d["Order Month Period"] = d["Order Date"].dt.to_period("M")

    grp = d.groupby("Sub-Category")
    total_sales = grp["Sales"].sum()
    avg_order_value = grp["Sales"].mean()

    monthly_sc = d.groupby(["Sub-Category", "Order Month Period"])["Sales"].sum().reset_index()
    volatility = monthly_sc.groupby("Sub-Category")["Sales"].std()

    yearly_sc = d.groupby(["Sub-Category", "Order Year"])["Sales"].sum().reset_index()

    def growth_rate(g):
        g = g.sort_values("Order Year")
        if len(g) < 2 or g["Sales"].iloc[0] == 0:
            return np.nan
        return (g["Sales"].iloc[-1] - g["Sales"].iloc[0]) / g["Sales"].iloc[0] * 100

    growth = yearly_sc.groupby("Sub-Category").apply(growth_rate)

    feat = pd.DataFrame(
        {
            "TotalSales": total_sales,
            "GrowthRate": growth,
            "Volatility": volatility,
            "AvgOrderValue": avg_order_value,
        }
    ).dropna()

    X = StandardScaler().fit_transform(feat)
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    feat["Cluster"] = km.fit_predict(X)

    overall_avg = feat[["TotalSales", "GrowthRate", "Volatility", "AvgOrderValue"]].mean()

    def label_cluster(row):
        labels = []
        labels.append("High Volume" if row["TotalSales"] >= overall_avg["TotalSales"] else "Low Volume")
        if row["GrowthRate"] >= overall_avg["GrowthRate"] * 1.3:
            labels.append("Growing Demand")
        elif row["GrowthRate"] <= overall_avg["GrowthRate"] * 0.5:
            labels.append("Declining/Slow Demand")
        labels.append("High Volatility" if row["Volatility"] >= overall_avg["Volatility"] else "Stable Demand")
        return ", ".join(labels)

    cluster_means = feat.groupby("Cluster")[["TotalSales", "GrowthRate", "Volatility", "AvgOrderValue"]].mean()
    cluster_means["Label"] = cluster_means.apply(label_cluster, axis=1)
    feat["Label"] = feat["Cluster"].map(cluster_means["Label"])

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pcs = pca.fit_transform(X)
    feat["PC1"], feat["PC2"] = pcs[:, 0], pcs[:, 1]

    return feat, cluster_means


STOCKING_STRATEGY = {
    "High Volume, Stable Demand": "Keep continuous safety stock; predictable, prioritize guaranteed availability.",
    "High Volume, Growing Demand, Stable Demand": "Increase safety stock ahead of trend; review reorder points monthly.",
    "Low Volume, Declining/Slow Demand": "Minimal stock, frequent small batches; candidate for SKU reduction.",
    "Low Volume, Stable Demand": "Lean stock with standard reorder cycle; low risk either way.",
    "High Volume, High Volatility": "Just-in-time / pre-order model; avoid over-committing capital.",
    "Low Volume, High Volatility": "Small batch, frequent reorders; monitor closely for spikes.",
}


# ----------------------------------------------------------------------------
# Sidebar navigation
# ----------------------------------------------------------------------------
st.sidebar.title("📊 Navigation")
page = st.sidebar.radio(
    "Go to",
    ["1. Sales Overview", "2. Forecast Explorer", "3. Anomaly Report", "4. Product Demand Segments"],
)

df = load_data()

st.sidebar.markdown("---")
st.sidebar.caption(
    f"Data range: {df['Order Date'].min().date()} → {df['Order Date'].max().date()}  \n"
    f"{len(df):,} orders across {df['Region'].nunique()} regions"
)

# ============================================================================
# PAGE 1 — Sales Overview Dashboard
# ============================================================================
if page == "1. Sales Overview":
    st.title("Sales Overview Dashboard")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Sales", f"${df['Sales'].sum():,.0f}")
    col2.metric("Total Orders", f"{df['Order ID'].nunique():,}")
    col3.metric("Avg Order Value", f"${df.groupby('Order ID')['Sales'].sum().mean():,.2f}")
    col4.metric("Avg Shipping Delay", f"{df['Shipping Delay'].mean():.1f} days")

    st.markdown("### Total Sales by Year")
    yearly = df.groupby("Order Year")["Sales"].sum().reset_index()
    fig = px.bar(yearly, x="Order Year", y="Sales", text_auto=".2s", color="Order Year",
                 color_continuous_scale="Blues")
    fig.update_layout(showlegend=False, coloraxis_showscale=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Monthly Sales Trend")
    monthly = df.set_index("Order Date").resample("MS")["Sales"].sum().reset_index()
    fig2 = px.line(monthly, x="Order Date", y="Sales", markers=True)
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("### Sales by Region & Category")
    c1, c2 = st.columns(2)
    with c1:
        region_filter = st.multiselect("Filter Region(s)", sorted(df["Region"].unique()),
                                        default=sorted(df["Region"].unique()))
    with c2:
        category_filter = st.multiselect("Filter Category(ies)", sorted(df["Category"].unique()),
                                          default=sorted(df["Category"].unique()))

    filtered = df[df["Region"].isin(region_filter) & df["Category"].isin(category_filter)]

    cc1, cc2 = st.columns(2)
    with cc1:
        by_region = filtered.groupby("Region")["Sales"].sum().reset_index().sort_values("Sales", ascending=False)
        fig3 = px.bar(by_region, x="Region", y="Sales", color="Region", text_auto=".2s")
        fig3.update_layout(showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)
    with cc2:
        by_cat = filtered.groupby("Category")["Sales"].sum().reset_index().sort_values("Sales", ascending=False)
        fig4 = px.bar(by_cat, x="Category", y="Sales", color="Category", text_auto=".2s")
        fig4.update_layout(showlegend=False)
        st.plotly_chart(fig4, use_container_width=True)

# ============================================================================
# PAGE 2 — Forecast Explorer
# ============================================================================
elif page == "2. Forecast Explorer":
    st.title("Forecast Explorer")
    st.caption("Forecasts are generated with XGBoost (the best-performing model from Task 3 "
               "model comparison in `analysis.ipynb`), using lag features + rolling averages.")

    col1, col2 = st.columns(2)
    with col1:
        dim = st.selectbox("Select dimension", ["Overall", "Category", "Region"])
    with col2:
        if dim == "Category":
            value = st.selectbox("Select Category", sorted(df["Category"].unique()))
        elif dim == "Region":
            value = st.selectbox("Select Region", sorted(df["Region"].unique()))
        else:
            value = None

    horizon = st.slider("Forecast horizon (months ahead)", min_value=1, max_value=3, value=3)

    if dim == "Category":
        series = get_monthly_series(df, category=value)
        title_suffix = f"Category: {value}"
    elif dim == "Region":
        series = get_monthly_series(df, region=value)
        title_suffix = f"Region: {value}"
    else:
        series = get_monthly_series(df)
        title_suffix = "Overall"

    with st.spinner("Training model and generating forecast..."):
        forecast, mae, rmse = forecast_xgboost(series, horizon=3)
    forecast = forecast.iloc[:horizon]

    fig = go.Figure()
    recent = series.iloc[-15:]
    fig.add_trace(go.Scatter(x=recent.index, y=recent.values, mode="lines+markers", name="Actual"))
    connector_x = [recent.index[-1]] + list(forecast.index)
    connector_y = [recent.values[-1]] + list(forecast.values)
    fig.add_trace(go.Scatter(x=connector_x, y=connector_y, mode="lines+markers", name="Forecast",
                              line=dict(dash="dash", color="firebrick")))
    fig.update_layout(title=f"{horizon}-Month Forecast — {title_suffix}",
                       xaxis_title="Month", yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Forecast values")
    st.dataframe(forecast.rename("Forecasted Sales ($)").round(2).to_frame())

    st.markdown("#### Model performance (backtested on last 3 known months)")
    m1, m2 = st.columns(2)
    m1.metric("MAE", f"${mae:,.0f}")
    m2.metric("RMSE", f"${rmse:,.0f}")

# ============================================================================
# PAGE 3 — Anomaly Report
# ============================================================================
elif page == "3. Anomaly Report":
    st.title("Anomaly Report")
    st.caption("Weekly sales anomalies detected via Isolation Forest and rolling Z-score (window=8 weeks, |z|>2).")

    weekly_series = get_weekly_series(df)
    weekly_df = run_anomaly_detection(weekly_series)

    method = st.radio("Detection method to display", ["Both", "Isolation Forest", "Z-Score"], horizontal=True)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly_df["Week"], y=weekly_df["Sales"], mode="lines", name="Weekly Sales"))

    if method in ("Both", "Isolation Forest"):
        iso_pts = weekly_df[weekly_df["is_anomaly_iso"]]
        fig.add_trace(go.Scatter(x=iso_pts["Week"], y=iso_pts["Sales"], mode="markers",
                                  name="Isolation Forest Anomaly",
                                  marker=dict(color="crimson", size=11, symbol="x")))
    if method in ("Both", "Z-Score"):
        z_pts = weekly_df[weekly_df["is_anomaly_z"]]
        fig.add_trace(go.Scatter(x=z_pts["Week"], y=z_pts["Sales"], mode="markers",
                                  name="Z-Score Anomaly",
                                  marker=dict(color="orange", size=11, symbol="diamond")))

    fig.update_layout(title="Weekly Sales with Detected Anomalies", xaxis_title="Week", yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    col1.metric("Isolation Forest anomalies", int(weekly_df["is_anomaly_iso"].sum()))
    col2.metric("Z-Score anomalies", int(weekly_df["is_anomaly_z"].sum()))
    col3.metric("Flagged by both", int((weekly_df["is_anomaly_iso"] & weekly_df["is_anomaly_z"]).sum()))

    st.markdown("#### Detected anomaly dates")
    anomaly_table = weekly_df[weekly_df["is_anomaly_any"]][["Week", "Sales", "is_anomaly_iso", "is_anomaly_z"]].copy()
    anomaly_table.columns = ["Week", "Sales ($)", "Isolation Forest", "Z-Score"]
    st.dataframe(anomaly_table.sort_values("Week"), use_container_width=True)

# ============================================================================
# PAGE 4 — Product Demand Segments
# ============================================================================
elif page == "4. Product Demand Segments":
    st.title("Product Demand Segments")
    st.caption("Sub-categories clustered by Total Sales, Growth Rate, Volatility, and Avg Order Value (KMeans, k=4).")

    feat, cluster_means = run_clustering(df, k=4)

    fig = px.scatter(
        feat.reset_index(), x="PC1", y="PC2", color="Label", text="Sub-Category",
        hover_data=["TotalSales", "GrowthRate", "Volatility", "AvgOrderValue"],
        title="Product Sub-Category Demand Clusters (PCA-reduced)"
    )
    fig.update_traces(textposition="top center", marker=dict(size=14))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Sub-categories by cluster")
    display_table = feat.reset_index()[["Sub-Category", "Cluster", "Label", "TotalSales", "GrowthRate",
                                         "Volatility", "AvgOrderValue"]].sort_values("Cluster")
    display_table.columns = ["Sub-Category", "Cluster #", "Demand Label", "Total Sales ($)",
                              "Growth Rate (%)", "Volatility", "Avg Order Value ($)"]
    st.dataframe(display_table.round(1), use_container_width=True)

    st.markdown("#### Recommended stocking strategy per cluster")
    for label in cluster_means["Label"].unique():
        strategy = STOCKING_STRATEGY.get(label, "Review manually — monitor demand pattern before committing stock levels.")
        members = feat[feat["Label"] == label].index.tolist()
        st.markdown(f"**{label}** ({', '.join(members)})  \n{strategy}")
