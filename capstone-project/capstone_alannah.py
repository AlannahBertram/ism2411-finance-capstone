# ism2411-capstone project
#Project: Finance dataset analysis
#Author: Alannah Bertram
#Data: December 2026

#Business questions
# - Did profit grow or decline quarter over quarter? 
# - Which region has the highest average loan amount?
# - Which industries have the highest average loan amounts?

# 1. LOAD

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as ticker

Project_dir = Path(__file__).resolve().parent
data_file = Project_dir / "data" / "capstone_finance.csv"
df = pd.read_csv(data_file)
print("RAW DATASET")
print("Raw shape:", df.shape)
print("First five rows:")
print(df.head())
print("\nDataset information:")
df.info()
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:")
print(df.duplicated().sum())

# Standardize industry names so spelling and capitalization differences do not create seperate industry categories.
# 2. Inspect
print("\nIndustry Values")
print(sorted(df["Industry"].unique()))
print("\nLoan Status Values:")
print(df["Loan Status"].value_counts())
print("\nRegion Values:")
print(df["Region"].value_counts(dropna=False))
print("\nLoan amount examples:")
print(df["Loan Amount"].head(10).tolist())

# 3. CLEAN
print("\nProfit Examples:")
print(df["Profit"].head(10).tolist())
dates = pd.to_datetime(df["Application Date"], errors="coerce")
invalid_dates = df["Application Date"].notna() & dates.isna()
print("\nInvalid dates:", invalid_dates.sum())
# Convert dates to datetime format so they can be analyzed consistently. 
# Invalid dates become missing values instead of causing errors in analysis.
# 3
df_clean = df.copy()
# Remove exact duplicates rows to prevent counting the same data twice
df_clean = df_clean.drop_duplicates().copy()
df_clean["Industry"] = (
    df_clean["Industry"]
    .str.replace(r"\s+", " ", regex=True)  # Replace multiple spaces with a single space
    .str.strip()  # Remove leading and trailing spaces
    .str.title()  # Convert to title case
)
df_clean["Industry"] = df_clean["Industry"].replace({
    "Construction": "Construction",
    "Resturants": "Restaurants",
})
df_clean["Application Date"] = pd.to_datetime(
    df_clean["Application Date"],
     errors="coerce"
)
df_clean["Region"] = df_clean["Region"].fillna("Unknown")
# Convert loan amounts from dollar strings into numeric values
df_clean["Loan Amount"] = pd.to_numeric(
    df_clean["Loan Amount"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)
# Convert profit from dollar strings into numeric values
df_clean["Profit"] = pd.to_numeric(
    df_clean["Profit"].str.replace(r"[$,]", "", regex=True),
    errors="coerce"
)
# Correct known mispellings so industryies are grouped correctly
print("\nCleaned dataset")
print("Cleaned shape:", df_clean.shape)
print("n\Remaining missing values:")
print(df_clean.isnull().sum())
print("\nRemaining duplicate rows:")
print(df_clean.duplicated().sum())
print("\nStandardized industry names:")
print(sorted(df_clean["Industry"].unique()))
print("\nUpdated data types:")
print(df_clean.dtypes)

# 4. Descriptive summary
print("\nDescriptive summary statistics:")
print(df_clean.describe())

print("\nTotal profit by Industry and Region:")
print(df_clean.groupby(["Industry", "Region"])["Profit"].sum())

# Questions
# Question 1: Did profit grow or decline quarter over quarter?

df_clean["Quarter"] = df_clean["Application Date"].dt.to_period("Q")

quarterly_profit = df_clean.groupby("Quarter")["Profit"].sum()

print("\nTotal Profit by Quarter:")
print(quarterly_profit)

print("\nQuarter-over-Quarter Profit Change (%):")
print(quarterly_profit.pct_change() * 100)

# Create chart
plt.figure(figsize=(10, 6))
quarterly_profit.plot(kind="bar", color="steelblue")

plt.title("Profit by Quarter")
plt.xlabel("Quarter")
plt.ylabel("Total Profit ($)")
plt.xticks(rotation=45)

# Display actual dollar amounts on the Y-axis
plt.ticklabel_format(axis="y", style="plain")
plt.gca().yaxis.set_major_formatter(
    ticker.StrMethodFormatter('${x:,.0f}')
)

plt.tight_layout()
plt.savefig("profit_by_quarter.png")
plt.show()
plt.close()


# Question 2: Which region has the highest average loan amount?

print("\nQUESTION 2 STARTING", flush=True)

print("\nChecking loan amounts:")
print(df_clean["Loan Amount"].head(), flush=True)

print("\nAverage Loan Amount by Region:")

average_loan_by_region = df_clean.groupby("Region")["Loan Amount"].mean()

print(average_loan_by_region.sort_values(ascending=False), flush=True)

plt.figure(figsize=(10, 6))
average_loan_by_region.sort_values(ascending=False).plot(
    kind="bar",
    color="seagreen"
)

plt.title("Average Loan Amount by Region")
plt.xlabel("Region")
plt.ylabel("Average Loan Amount ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("average_loan_amount_by_region.png")
plt.show()
plt.close()

# Question 3: Which industries have the highest average loan amounts?

average_loan_amount = (
    df_clean.groupby("Industry")["Loan Amount"]
    .mean()
    .sort_values(ascending=False)
)

print("\nAverage Loan Amount by Industry:")
print(average_loan_amount)

# Create chart
plt.figure(figsize=(10, 6))
average_loan_amount.plot(kind="bar", color="darkorange")

plt.title("Average Loan Amount by Industry")
plt.xlabel("Industry")
plt.ylabel("Average Loan Amount ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("average_loan_amount_by_industry.png")
plt.show()
plt.close()
# Finding: The industry with the tallest bar has the highest average loan amount.
# Save clean data
output_file = Project_dir / "data" / "clean_data.csv"

df_clean.to_csv(output_file, index=False)

print("\nCapstone complete. Clean data saved to:", output_file)
