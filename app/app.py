import streamlit as st
import pandas as pd
import plotly.express as px
import os

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="RetailPulse", page_icon="🛒", layout="wide")

# --- LOAD DATA CACHING ---
import pathlib
ROOT_DIR = pathlib.Path(__file__).parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "cleaned_retail.csv"

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    return df

# Check if data exists
if not os.path.exists(DATA_PATH):
    st.error(f"Processed data not found! Looking at: {DATA_PATH}")
    st.stop()

df = load_data()

# --- SIDEBAR ---
st.sidebar.title(" RetailPulse")
st.sidebar.markdown("AI-Powered Retail Analytics")
st.sidebar.markdown("---")
st.sidebar.markdown("### Navigation")
st.sidebar.markdown("Use the pages on the left to navigate:")
st.sidebar.markdown("-  Sales Analytics")
st.sidebar.markdown("- Customer Segmentation")
st.sidebar.markdown("-  Demand Forecasting")
st.sidebar.markdown("-  Churn Prediction")
st.sidebar.markdown("-  Inventory Optimization")

# --- MAIN PAGE CONTENT ---
st.title(" RetailPulse — AI-Powered Retail Analytics")
st.markdown("### Transforming Retail Intelligence with AI-Driven Insights")
st.markdown("---")

# Calculate KPIs safely
total_revenue = df['TotalPrice'].sum()
total_orders = df['Invoice'].nunique()
total_customers = df['Customer ID'].nunique()
avg_order_value = total_revenue / total_orders if total_orders > 0 else 0

# Display KPIs
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(label="Total Revenue (£)", value=f"{total_revenue:,.0f}")
with col2:
    st.metric(label="Total Orders", value=f"{total_orders:,}")
with col3:
    st.metric(label="Total Customers", value=f"{total_customers:,}")
with col4:
    st.metric(label="Avg Order Value (£)", value=f"{avg_order_value:,.2f}")

st.markdown("---")

st.markdown("## Quick Overview: Monthly Revenue Trend")

# FIX: Changed 'M' to 'ME' (Month End) for Pandas 2.2.0+ compatibility
monthly_sales = df.resample('ME', on='InvoiceDate')['TotalPrice'].sum().reset_index()
monthly_sales['InvoiceDate'] = monthly_sales['InvoiceDate'].dt.strftime('%Y-%m')

fig = px.bar(monthly_sales, x='InvoiceDate', y='TotalPrice', 
             labels={'InvoiceDate': 'Month', 'TotalPrice': 'Revenue (£)'},
             color='TotalPrice', color_continuous_scale='Blues')
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
st.markdown("###  About This Project")
st.markdown("""
This platform utilizes advanced Machine Learning models to solve core retail challenges:
- **Customer Segmentation:** K-Means clustering combined with RFM analysis.
- **Demand Forecasting:** Facebook Prophet time-series modeling.
- **Churn Prediction:** XGBoost classification with behavioral features.
- **Inventory Optimization:** ABC Analysis for stock prioritization.
""")