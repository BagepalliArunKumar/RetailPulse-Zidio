import pandas as pd
import numpy as np
import joblib
import os
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from prophet import Prophet
import xgboost as xgb

warnings.filterwarnings('ignore')

# Create directories
os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

print("🚀 Starting Corrected Data Processing & Model Training...")

# 1. LOAD DATA (Read BOTH sheets and combine them)
print("Loading and combining both sheets of dataset...")
sheet1 = pd.read_excel("data/raw/online_retail_II.xlsx", sheet_name="Year 2009-2010")
sheet2 = pd.read_excel("data/raw/online_retail_II.xlsx", sheet_name="Year 2010-2011")
df = pd.concat([sheet1, sheet2], ignore_index=True)

# Standardize column names
df.columns = df.columns.str.strip()

# 2. DATA CLEANING
print("Cleaning data...")
df = df[~df['Invoice'].astype(str).str.startswith('C')] # Remove cancellations
df = df.dropna(subset=['Customer ID']) # Remove missing customers
df = df[(df['Quantity'] > 0) & (df['Price'] > 0)] # Keep only valid sales
df['TotalPrice'] = df['Quantity'] * df['Price']
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Save cleaned data
df.to_csv("data/processed/cleaned_retail.csv", index=False)
print("✅ Cleaned data saved.")

# 3. CUSTOMER SEGMENTATION (Dynamic K-Means Labeling)
print("Training Customer Segmentation model (K-Means)...")
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)

# Calculate RFM
rfm = df.groupby('Customer ID').agg(
    Recency=('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
    Frequency=('Invoice', 'nunique'),
    Monetary=('TotalPrice', 'sum')
).reset_index()

# Scale data
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])

# Train KMeans
kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# --- CRITICAL FIX: Dynamically map clusters based on Centroids ---
# Create a dataframe of cluster centers
centroids = pd.DataFrame(scaler.inverse_transform(kmeans.cluster_centers_), 
                         columns=['Recency', 'Frequency', 'Monetary'])
centroids['Cluster'] = centroids.index

# Sort by best customers: Low Recency (recent), High Frequency, High Monetary
centroids_sorted = centroids.sort_values(by=['Monetary', 'Frequency', 'Recency'], 
                                         ascending=[False, False, True])

# Assign labels in order of sorted centroids
labels = ['Champions', 'Loyal', 'At-Risk', 'Hibernating']
cluster_map = dict(zip(centroids_sorted['Cluster'], labels))
rfm['Segment'] = rfm['Cluster'].map(cluster_map)

# Save RFM data and models
rfm.to_csv("data/processed/rfm_data.csv", index=False)
joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
print("✅ K-Means model trained with dynamic labels.")

# 4. DEMAND FORECASTING (Prophet)
print("Training Demand Forecasting model (Prophet)...")
# Resample to daily sales
daily_sales = df.groupby('InvoiceDate')['TotalPrice'].sum().resample('D').sum().reset_index()
daily_sales.columns = ['ds', 'y']
daily_sales['y'] = daily_sales['y'].fillna(0) # Fill days with no sales

prophet_model = Prophet(daily_seasonality=True, yearly_seasonality=True)
prophet_model.fit(daily_sales)
joblib.dump(prophet_model, "models/prophet_model.pkl")
print("✅ Prophet model trained and saved.")

# 5. CHURN PREDICTION (XGBoost with proper features)
print("Training Churn Prediction model (XGBoost)...")
# Define Target: Churn if Recency > 90 days
rfm['Churn'] = (rfm['Recency'] > 90).astype(int)

# --- CRITICAL FIX: Add behavioral features and remove Recency to prevent leakage ---
# Calculate additional behavioral features
customer_behavior = df.groupby('Customer ID').agg(
    TotalQuantity=('Quantity', 'sum'),
    UniqueProducts=('StockCode', 'nunique'),
    AvgOrderValue=('TotalPrice', 'mean')
).reset_index()

# Merge with RFM
churn_df = pd.merge(rfm, customer_behavior, on='Customer ID')

# Features to use (NO Recency, as it directly leaks the 90-day target)
features = ['Frequency', 'Monetary', 'TotalQuantity', 'UniqueProducts', 'AvgOrderValue']
X = churn_df[features]
y = churn_df['Churn']

# Train XGBoost
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
xgb_model.fit(X, y)

# Save model and feature list
joblib.dump(xgb_model, "models/xgb_churn_model.pkl")
joblib.dump(features, "models/churn_features.pkl") # Save features for dashboard
print("✅ XGBoost Churn model trained with behavioral features.")

# 6. INVENTORY OPTIMIZATION (ABC Analysis)
print("Calculating Inventory Optimization (ABC Analysis)...")
product_revenue = df.groupby('Description')['TotalPrice'].sum().sort_values(ascending=False).reset_index()
product_revenue['Cumulative_Revenue'] = product_revenue['TotalPrice'].cumsum()
total_revenue = product_revenue['TotalPrice'].sum()
product_revenue['Cumulative_Percentage'] = (product_revenue['Cumulative_Revenue'] / total_revenue) * 100

def assign_abc(percentage):
    if percentage <= 70: return 'A' # Top 20% products making 70% revenue
    elif percentage <= 90: return 'B'
    else: return 'C'

product_revenue['ABC_Class'] = product_revenue['Cumulative_Percentage'].apply(assign_abc)
product_revenue.to_csv("data/processed/inventory_abc.csv", index=False)
print("✅ Inventory ABC Analysis saved.")

print("\n🎉 ALL CORRECTIONS APPLIED. MODELS TRAINED SUCCESSFULLY!")