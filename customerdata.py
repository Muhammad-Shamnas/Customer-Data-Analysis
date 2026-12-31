import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

customer = pd.read_csv(
    r"C:\Users\ASUS\OneDrive\Desktop\5 PROJECT DATA\3 customer\python\3 customer data.csv"
)

print(customer.head())
print("Dataset Shape:", customer.shape)
print("Columns:", customer.columns.tolist())
# 1. Dataset information
print("\n--- DATASET INFO ---")
customer.info()

# 2. Missing values
print("\n--- MISSING VALUES ---")
print(customer.isnull().sum())

# 3. Duplicate rows
print("\n--- DUPLICATE ROWS ---")
print(customer.duplicated().sum())

# 4. Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(customer.describe())

print("\n--- INVALID VALUE CHECK ---")

print("Quantity <= 0:", (customer["Quantity"] <= 0).sum())

print("UnitPrice <= 0:", (customer["UnitPrice"] <= 0).sum())

print("TotalPrice <= 0:", (customer["TotalPrice"] <= 0).sum())

print("Invalid ReviewRating:",
      (~customer["ReviewRating"].between(1, 5)).sum())

print("Invalid PurchaseDate:",
      pd.to_datetime(
          customer["PurchaseDate"],
          errors="coerce"
      ).isna().sum())

# BUSINESS KPI ANALYSIS

customer["PurchaseDate"] = pd.to_datetime(
    customer["PurchaseDate"], errors="coerce"
)

customer["purchase_year"] = customer["PurchaseDate"].dt.year
customer["purchase_month"] = customer["PurchaseDate"].dt.month

total_revenue = customer["TotalPrice"].sum()
total_transactions = len(customer)
unique_customers = customer["CustomerID"].nunique()
total_quantity = customer["Quantity"].sum()
average_order_value = total_revenue / total_transactions
average_rating = customer["ReviewRating"].mean()

print("\n--- BUSINESS KPIs ---")
print("Total Revenue:", round(total_revenue, 2))
print("Total Transactions:", total_transactions)
print("Unique Customers:", unique_customers)
print("Total Quantity Sold:", total_quantity)
print("Average Order Value:", round(average_order_value, 2))
print("Average Review Rating:", round(average_rating, 2))

# YEAR-WISE SALES ANALYSIS

yearly_sales = customer.groupby("purchase_year").agg(
    total_revenue=("TotalPrice", "sum"),
    total_transactions=("CustomerID", "size"),
    unique_customers=("CustomerID", "nunique"),
    total_quantity=("Quantity", "sum")
).round(2)

print("\n--- YEAR-WISE SALES ---")
print(yearly_sales)

# YEAR-WISE REVENUE GROWTH %

yearly_sales["growth_percentage"] = (
    yearly_sales["total_revenue"].pct_change() * 100
).round(2)

print("\n--- YEAR-WISE REVENUE GROWTH ---")
print(yearly_sales)
# MONTH-WISE SALES ANALYSIS

monthly_sales = customer.groupby(
    ["purchase_year", "purchase_month"]
).agg(
    total_revenue=("TotalPrice", "sum"),
    total_transactions=("CustomerID", "size"),
    unique_customers=("CustomerID", "nunique"),
    total_quantity=("Quantity", "sum")
).round(2)

print("\n--- MONTH-WISE SALES ---")
print(monthly_sales)

# TOP 5 MONTHS BY REVENUE

print("\n--- TOP 5 MONTHS BY REVENUE ---")
print(
    monthly_sales.sort_values(
        by="total_revenue", ascending=False
    ).head(5)
)

# CATEGORY ANALYSIS

category_analysis = customer.groupby("ProductCategory").agg(
    total_revenue=("TotalPrice", "sum"),
    total_transactions=("CustomerID", "size"),
    unique_customers=("CustomerID", "nunique"),
    total_quantity=("Quantity", "sum"),
    average_rating=("ReviewRating", "mean")
).round(2)

# Revenue contribution percentage
category_analysis["revenue_percentage"] = (
    category_analysis["total_revenue"]
    / category_analysis["total_revenue"].sum()
    * 100
).round(2)

# Sort by revenue: highest to lowest
category_analysis = category_analysis.sort_values(
    by="total_revenue", ascending=False
)

print("\n--- CATEGORY ANALYSIS ---")
print(category_analysis)

print("\n--- TOP CATEGORY BY REVENUE ---")
print(category_analysis.head(1))

# PRODUCT ANALYSIS

product_analysis = customer.groupby("Product").agg(
    total_revenue=("TotalPrice", "sum"),
    total_transactions=("CustomerID", "size"),
    unique_customers=("CustomerID", "nunique"),
    total_quantity=("Quantity", "sum"),
    average_rating=("ReviewRating", "mean")
).round(2)

product_analysis = product_analysis.sort_values(
    by="total_revenue", ascending=False
)

print("\n--- TOP 10 PRODUCTS BY REVENUE ---")
print(product_analysis.head(10))

print("\n--- TOP 10 PRODUCTS BY QUANTITY ---")
print(
    product_analysis.sort_values(
        by="total_quantity", ascending=False
    ).head(10)
)

print("\n--- LOWEST 5 PRODUCTS BY REVENUE ---")
print(product_analysis.tail(5))

# PAYMENT ANALYSIS

payment_analysis = customer.groupby("PaymentMethod").agg(
    total_revenue=("TotalPrice", "sum"),
    total_transactions=("CustomerID", "size"),
    unique_customers=("CustomerID", "nunique"),
    total_quantity=("Quantity", "sum"),
    average_rating=("ReviewRating", "mean")
).round(2)

payment_analysis["revenue_percentage"] = (
    payment_analysis["total_revenue"]
    / payment_analysis["total_revenue"].sum()
    * 100
).round(2)

payment_analysis = payment_analysis.sort_values(
    by="total_revenue", ascending=False
)

print("\n--- PAYMENT ANALYSIS ---")
print(payment_analysis)

print("\n--- MOST USED PAYMENT METHOD ---")
print(
    payment_analysis.sort_values(
        by="total_transactions", ascending=False
    ).head(1)
)
# CUSTOMER ANALYSIS

customer_analysis = customer.groupby(
    ["CustomerID", "CustomerName"]
).agg(
    total_revenue=("TotalPrice", "sum"),
    total_transactions=("Product", "size"),
    total_quantity=("Quantity", "sum"),
    average_rating=("ReviewRating", "mean")
).round(2)

customer_analysis = customer_analysis.sort_values(
    by="total_revenue", ascending=False
)

print("\n--- TOP 10 CUSTOMERS BY REVENUE ---")
print(customer_analysis.head(10))

print("\n--- TOP 10 CUSTOMERS BY TRANSACTIONS ---")
print(
    customer_analysis.sort_values(
        by="total_transactions", ascending=False
    ).head(10)
)

print("\n--- CUSTOMER SUMMARY ---")
print("Total Unique Customers:", customer["CustomerID"].nunique())
print("Repeat Customers:", (customer_analysis["total_transactions"] > 1).sum())
print(
    "Repeat Customer Percentage:",
    round(
        (customer_analysis["total_transactions"] > 1).mean() * 100,
        2
    ),
    "%"
)
# VISUALIZATIONS

# 1. Year-wise Revenue
plt.figure(figsize=(8, 5))
yearly_sales["total_revenue"].plot(kind="bar")
plt.title("Year-wise Revenue")
plt.xlabel("Year")
plt.ylabel("Revenue")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()

# 2. Revenue by Product Category
plt.figure(figsize=(8, 5))
category_analysis["total_revenue"].sort_values().plot(kind="barh")
plt.title("Revenue by Product Category")
plt.xlabel("Revenue")
plt.ylabel("Category")
plt.tight_layout()
plt.show()

# 3. Top 5 Products by Revenue
plt.figure(figsize=(8, 5))
product_analysis["total_revenue"].nlargest(5).sort_values().plot(kind="barh")
plt.title("Top 5 Products by Revenue")
plt.xlabel("Revenue")
plt.ylabel("Product")
plt.tight_layout()
plt.show()

# 4. Revenue by Payment Method
plt.figure(figsize=(8, 5))
payment_analysis["total_revenue"].sort_values().plot(kind="bar")
plt.title("Revenue by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Revenue")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()