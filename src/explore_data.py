import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

df = pd.read_csv("data/telco_churn.csv")

print("=" * 60)
print("FIRST 5 ROWS")
print("=" * 60)
print(df.head())

print("\n" + "=" * 60)
print("COLUMN NAMES")
print("=" * 60)
print(list(df.columns))

print("\n" + "=" * 60)
print("BASIC STATS")
print("=" * 60)
print(f"Total customers: {len(df)}")

churn_col = "Churn"
churn_rate = (df[churn_col] == "Yes").mean() * 100
print(f"Overall churn rate: {churn_rate:.2f}%")

print("\n" + "=" * 60)
print("COLUMNS WITH DATA TYPES")
print("=" * 60)
print(df.dtypes)

print("\n" + "=" * 60)
print("MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing = missing[missing > 0]
if missing.empty:
    print("No missing values (NaN) detected by pandas.")
else:
    print(missing)

# TotalCharges is often stored as string with blank entries for new customers
print("\n" + "=" * 60)
print("BLANK/WHITESPACE STRINGS PER COLUMN (common in this dataset)")
print("=" * 60)
for col in df.select_dtypes(include="object").columns:
    blank_count = (df[col].astype(str).str.strip() == "").sum()
    if blank_count > 0:
        print(f"{col}: {blank_count} blank values")
