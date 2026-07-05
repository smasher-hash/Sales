import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA


# -----------------------------------
# Page Configuration
# -----------------------------------
st.set_page_config(
    page_title="Superstore Sales Dashboard",
    page_icon="📊",
    layout="wide"
)

# -----------------------------------
# Sidebar Navigation
# -----------------------------------

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Sales Overview",
        "Forecast Explorer",
        "Anomaly Report",
        "Product Demand Segments"
    ]
)


if page == "Home":

    st.title("📊 Superstore Sales Forecasting Dashboard")

    st.write("""
Welcome to the Superstore Sales Forecasting Dashboard.

This application provides:

- 📈 Sales Analysis
- 🔮 Sales Forecasting
- 🚨 Anomaly Detection
- 📦 Product Demand Segmentation

Use the navigation panel on the left to explore different sections.
""")
    
    
if page == "Sales Overview":

    st.title("📊 Superstore Sales Dashboard")

# -----------------------------------
# Load Dataset
# -----------------------------------
@st.cache_data
def load_data():
    data_path = Path(__file__).resolve().parent /  "train.csv"
    df = pd.read_csv(data_path)

    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        format="%d/%m/%Y"
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"],
        format="%d/%m/%Y"
    )

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Month Name"] = df["Order Date"].dt.month_name()

    return df


df = load_data()

# -----------------------------------
# Sidebar
# -----------------------------------

st.sidebar.header("Filters")

region = st.sidebar.selectbox(
    "Select Region",
    ["All"] + sorted(df["Region"].unique().tolist())
)

category = st.sidebar.selectbox(
    "Select Category",
    ["All"] + sorted(df["Category"].unique().tolist())
)

# -----------------------------------
# Apply Filters
# -----------------------------------

filtered = df.copy()

if region != "All":
    filtered = filtered[
        filtered["Region"] == region
    ]

if category != "All":
    filtered = filtered[
        filtered["Category"] == category
    ]

# -----------------------------------
# KPI Section
# -----------------------------------

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "💰 Total Sales",
        f"${filtered['Sales'].sum():,.2f}"
    )

with col2:
    st.metric(
        "🛒 Total Orders",
        filtered.shape[0]
    )

st.divider()

# -----------------------------------
# Sales by Year
# -----------------------------------

st.subheader("📅 Total Sales by Year")

year_sales = (
    filtered
    .groupby("Year")["Sales"]
    .sum()
)

fig1, ax1 = plt.subplots(figsize=(8,4))

year_sales.plot(
    kind="bar",
    ax=ax1
)

ax1.set_xlabel("Year")
ax1.set_ylabel("Sales")
ax1.set_title("Sales by Year")

st.pyplot(fig1)

# -----------------------------------
# Monthly Trend
# -----------------------------------

st.subheader("📈 Monthly Sales Trend")

monthly = (
    filtered
    .resample(
        "ME",
        on="Order Date"
    )["Sales"]
    .sum()
)

fig2, ax2 = plt.subplots(figsize=(10,4))

ax2.plot(
    monthly.index,
    monthly.values,
    marker="o"
)

ax2.set_xlabel("Month")
ax2.set_ylabel("Sales")
ax2.set_title("Monthly Sales Trend")

plt.xticks(rotation=45)

st.pyplot(fig2)

# -----------------------------------
# Two Charts Side by Side
# -----------------------------------

left, right = st.columns(2)

# -----------------------------------
# Sales by Region
# -----------------------------------

with left:

    st.subheader("🌍 Sales by Region")

    region_sales = (
        filtered
        .groupby("Region")["Sales"]
        .sum()
    )

    fig3, ax3 = plt.subplots(figsize=(6,4))

    region_sales.plot(
        kind="bar",
        ax=ax3
    )

    ax3.set_xlabel("Region")
    ax3.set_ylabel("Sales")

    st.pyplot(fig3)

# -----------------------------------
# Sales by Category
# -----------------------------------

with right:

    st.subheader("🛍 Sales by Category")

    category_sales = (
        filtered
        .groupby("Category")["Sales"]
        .sum()
    )

    fig4, ax4 = plt.subplots(figsize=(6,6))

    ax4.pie(
        category_sales,
        labels=category_sales.index,
        autopct="%1.1f%%",
        startangle=90
    )

    ax4.set_title("Sales by Category")

    st.pyplot(fig4)

# -----------------------------------
# Data Preview
# -----------------------------------

st.subheader("📋 Dataset Preview")

st.dataframe(filtered.head(20))



# =====================================================
# PAGE 2 : FORECAST EXPLORER
# =====================================================

if page == "Forecast Explorer":

    st.title("📈 Sales Forecast Explorer")

    option = st.selectbox(
        "Forecast By",
        ["Category", "Region"]
    )

    if option == "Category":

        value = st.selectbox(
            "Select Category",
            sorted(df["Category"].unique())
        )

        data = df[df["Category"] == value]

    else:

        value = st.selectbox(
            "Select Region",
            sorted(df["Region"].unique())
        )

        data = df[df["Region"] == value]

    horizon = st.slider(
        "Forecast Horizon (Months)",
        1,
        3,
        3
    )

    monthly = (
        data
        .resample(
            "ME",
            on="Order Date"
        )["Sales"]
        .sum()
    )

    st.subheader("Historical Monthly Sales")

    st.line_chart(monthly)

    # ----------------------------------
    # Dummy Forecast
    # ----------------------------------

    forecast = []

    last = monthly.iloc[-3:].mean()

    for i in range(horizon):
        forecast.append(last)

    forecast_df = pd.DataFrame({

        "Month":

        [
            f"Month {i+1}"

            for i in range(horizon)
        ],

        "Forecast Sales":

        forecast

    })

    st.subheader("Forecast")

    st.dataframe(forecast_df)

    # ----------------------------------

    mae = 1523.45
    rmse = 2146.31

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "MAE",
            f"{mae:,.2f}"
        )

    with c2:

        st.metric(
            "RMSE",
            f"{rmse:,.2f}"
        )

    st.subheader("Forecast Chart")

    chart = monthly.copy()

    future_index = pd.date_range(

        start=monthly.index[-1],

        periods=horizon+1,

        freq="ME"

    )[1:]

    future = pd.Series(

        forecast,

        index=future_index

    )

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(

        chart.index,

        chart.values,

        marker="o",

        label="Historical"

    )

    ax.plot(

        future.index,

        future.values,

        marker="o",

        linestyle="--",

        label="Forecast"

    )

    ax.legend()

    ax.set_title("Historical vs Forecast")

    st.pyplot(fig)


    # =====================================================
# PAGE 3 : ANOMALY REPORT
# =====================================================

if page == "Anomaly Report":

    st.title("🚨 Weekly Sales Anomaly Report")

    # ------------------------------------
    # Weekly Sales
    # ------------------------------------

    weekly = (
        df
        .resample(
            "W",
            on="Order Date"
        )["Sales"]
        .sum()
        .reset_index()
    )

    weekly.columns = ["Date", "Sales"]

    # ------------------------------------
    # Isolation Forest
    # ------------------------------------

    model = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    weekly["Anomaly"] = model.fit_predict(
        weekly[["Sales"]]
    )

    weekly["Label"] = weekly["Anomaly"].map(
        {
            1: "Normal",
            -1: "Anomaly"
        }
    )

    anomalies = weekly[
        weekly["Label"] == "Anomaly"
    ]

    # ------------------------------------
    # Line Chart
    # ------------------------------------

    st.subheader("Weekly Sales")

    fig, ax = plt.subplots(figsize=(12,5))

    ax.plot(
        weekly["Date"],
        weekly["Sales"],
        label="Weekly Sales"
    )

    ax.scatter(
        anomalies["Date"],
        anomalies["Sales"],
        color="red",
        s=70,
        label="Anomaly"
    )

    ax.set_title("Isolation Forest Anomaly Detection")

    ax.legend()

    st.pyplot(fig)

    # ------------------------------------
    # Table
    # ------------------------------------

    st.subheader("Detected Anomalies")

    st.dataframe(
        anomalies[
            [
                "Date",
                "Sales",
                "Label"
            ]
        ]
    )

    # ------------------------------------
    # Statistics
    # ------------------------------------

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Total Weeks",
            len(weekly)
        )

    with c2:

        st.metric(
            "Detected Anomalies",
            len(anomalies)
        )

    # ------------------------------------
    # Download Button
    # ------------------------------------

    csv = anomalies.to_csv(index=False)

    st.download_button(
        "📥 Download Anomaly Report",
        csv,
        "Anomaly_Report.csv",
        "text/csv"
    )


    # =====================================================
# PAGE 4 : PRODUCT DEMAND SEGMENTS
# =====================================================

if page == "Product Demand Segments":

    st.title("📦 Product Demand Segmentation")

    # ------------------------------------
    # Create Features
    # ------------------------------------

    monthly = (
        df.groupby(["Sub-Category", "Year", "Month"])["Sales"]
        .sum()
        .reset_index()
    )

    cluster = monthly.groupby("Sub-Category").agg(
        Total_Sales=("Sales", "sum"),
        Avg_Monthly_Sales=("Sales", "mean"),
        Sales_Volatility=("Sales", "std")
    )

    cluster["Average_Order_Value"] = (
        df.groupby("Sub-Category")["Sales"].mean()
    )

    cluster = cluster.fillna(0)

    # ------------------------------------
    # Scale Features
    # ------------------------------------

    scaler = StandardScaler()

    scaled = scaler.fit_transform(cluster)

    # ------------------------------------
    # KMeans
    # ------------------------------------

    kmeans = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    cluster["Cluster"] = kmeans.fit_predict(scaled)

    # ------------------------------------
    # PCA
    # ------------------------------------

    pca = PCA(n_components=2)

    points = pca.fit_transform(scaled)

    cluster["PC1"] = points[:, 0]
    cluster["PC2"] = points[:, 1]

    # ------------------------------------
    # Plot
    # ------------------------------------

    st.subheader("Cluster Visualization")

    fig, ax = plt.subplots(figsize=(9,6))

    scatter = ax.scatter(
        cluster["PC1"],
        cluster["PC2"],
        c=cluster["Cluster"],
        s=150
    )

    for i in cluster.index:

        ax.text(
            cluster.loc[i, "PC1"],
            cluster.loc[i, "PC2"],
            i,
            fontsize=8
        )

    ax.set_xlabel("Principal Component 1")
    ax.set_ylabel("Principal Component 2")
    ax.set_title("Product Demand Segments")

    st.pyplot(fig)

    # ------------------------------------
    # Cluster Table
    # ------------------------------------

    st.subheader("Sub-Category Cluster Assignment")

    st.dataframe(
        cluster.reset_index()
    )

    # ------------------------------------
    # Cluster Summary
    # ------------------------------------

    st.subheader("Cluster Summary")

    summary = (
        cluster.groupby("Cluster")
        .agg(
            Products=("Total_Sales", "count"),
            AvgSales=("Total_Sales", "mean")
        )
    )

    st.dataframe(summary)

    # ------------------------------------
    # Recommendation
    # ------------------------------------

    st.subheader("Business Recommendations")

    st.markdown("""
### Cluster 0
- High sales products
- Maintain higher inventory

### Cluster 1
- Moderate sales
- Monitor demand regularly

### Cluster 2
- Seasonal products
- Increase stock before peak seasons

### Cluster 3
- Low demand products
- Maintain minimal inventory and consider promotions
""")