"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Tony Wiley
Date:   December 2026

Business Questions:
  1. Is the loan portfolio making money overall, and how much do defaults cost
     compared with what the good loans earn?
  2. Which industries default the most, and which ones lose the bank money?
  3. How well does a borrower's credit score predict default, and at what score
     does a loan stop being profitable?
  4. Do higher interest rates make up for the extra risk of default?

AI Disclosure: I used Claude (an AI assistant) to help write and debug the
cleaning and chart code and to draft the report. I reviewed and ran all code
myself and checked the numbers against the output.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# All paths are built from this file's folder, so the script works no matter
# which folder you run it from.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "data", "capstone_finance.csv")
CHART_DIR = os.path.join(BASE_DIR, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# Chart colors: blue = money made, orange = money lost
BLUE = "#257de0"
ORANGE = "#f47230"
sns.set_theme(style="whitegrid")

# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Data quality issues I found when I first inspected the file (M13):
#   - Column names have spaces and capitals ("Loan Amount", "Loan Status")
#   - application_date: ~30 blanks, junk like "TBD", "pending", "unknown",
#     "00/00/0000", and dates typed other ways ("03/14/2025", "March 29 2025")
#   - loan_amount and profit are stored as text with "$" and "," ("$56,500.00")
#   - profit has negative values ("-$84,596.43") on every Default loan
#   - industry has typos: wrong capitals, extra spaces, plus two misspellings
#     ("Resturants", "Constrction")
#   - Blank cells: region (text, ~128 blank) and credit_score (number, ~91 blank)
#   - 40 exact duplicate rows (same loan entered twice)
#   - Impossible values: employees = 9999 (placeholder) and employees = 0

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names: lowercase with underscores, so code is easier to type
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicates FIRST
# Reason: a duplicate row is the same loan entered twice. Keeping it would
# count that loan's profit or loss two times.
before = len(df)
df = df.drop_duplicates()
print("Duplicate rows removed:", before - len(df))

# Fix money columns: strip "$" and "," and turn the text into numbers.
# The minus sign stays, so "-$45.00" becomes -45.0.
# Reason: you can't add up or average text.
for col in ["loan_amount", "profit"]:
    df[col] = (
        df[col].astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Keep negative profit values.
# Reason: a negative profit is the money the bank LOST when a borrower
# defaulted. Every Default loan is negative and no other status is. Dropping
# them would hide the bank's losses and make the portfolio look profitable
# when it is not.
print("Loans with negative profit:", (df["profit"] < 0).sum())
print(df.groupby("loan_status")["profit"].agg(["count", "min", "max"]))

# Parse application_date. format="mixed" handles "2025-03-14", "03/14/2025"
# and "March 14 2025". Junk ("TBD", "pending", "00/00/0000") and blanks
# become NaT (missing).
# Reason: I keep these loans instead of dropping them. None of my questions
# depend on the date, and dropping about 50 loans would throw away real loan
# outcomes and losses.
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
print("Unreadable or missing dates (kept as NaT):",
      df["application_date"].isna().sum())

# Fix industry typos: clean capitals and spaces first, then check what's left
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())    # this shows the two misspellings
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print("Industries after cleaning:", sorted(df["industry"].unique()))

# Fill blank region with "Unknown"
# Reason: the loan still happened and still made or lost money. I keep it in
# the totals and just leave "Unknown" out of any region-level comparison.
df["region"] = df["region"].str.strip().fillna("Unknown")

# Leave blank credit_score as missing (do NOT fill with the median)
# Reason: only about 2% are blank. Filling with the median (689) would push
# these loans into the 650–699 band and distort Question 3. pandas skips
# missing values when grouping, so they only drop out of that one question.
print("Missing credit scores:", df["credit_score"].isna().sum())

# Impossible values found with describe(): employees = 9999 and employees = 0
# Reason: 9999 is a placeholder someone typed, and a business with zero
# employees can't run day to day. I set these to missing instead of deleting
# the loan, because the loan amount, rate and outcome are still real.
bad_emp = df["employees"].isin([0, 9999])
print("Impossible employee counts set to missing:", bad_emp.sum())
df.loc[bad_emp, "employees"] = pd.NA

# Sanity check the other number columns are in a believable range
# (credit scores 300–850, rates 0–30%, terms 12–84 months). All pass.
print(df[["credit_score", "interest_rate", "term_months"]].describe())

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# defaulted = 1 if the loan defaulted, 0 if not. The average of this column
# is the default rate.
df["defaulted"] = (df["loan_status"] == "Default").astype(int)

# Credit score bands for Question 3
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 600, 650, 700, 750, 900],
    labels=["Under 600", "600–649", "650–699", "700–749", "750+"],
    right=False,
)

# Interest rate bands for Question 4
df["rate_band"] = pd.cut(
    df["interest_rate"],
    bins=[0, 8, 10, 12, 14, 100],
    labels=["Under 8%", "8–9.99%", "10–11.99%", "12–13.99%", "14%+"],
    right=False,
)

df["quarter"] = df["application_date"].dt.quarter

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoans by status:")
print(df["loan_status"].value_counts())
print("\nNet profit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))


def money(x):
    """Format a number as $1.2M or $45K for chart labels."""
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1_000_000:
        return f"{sign}${x / 1_000_000:.1f}M"
    return f"{sign}${x / 1_000:.0f}K"


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: Is the portfolio making money overall, and how much do defaults cost
#     compared with what the good loans earn?
total_lent = df["loan_amount"].sum()
earned = df.loc[df["profit"] > 0, "profit"].sum()
lost = df.loc[df["profit"] < 0, "profit"].sum()
net = df["profit"].sum()
default_share = df["defaulted"].mean()
print(f"\nQ1  Total lent: ${total_lent:,.0f}")
print(f"Q1  Earned on good loans: ${earned:,.0f}")
print(f"Q1  Lost on defaults: ${lost:,.0f}")
print(f"Q1  Net profit: ${net:,.0f}")
print(f"Q1  Default share of loans: {default_share:.1%}")

q1 = pd.DataFrame({
    "item": ["Earned on good loans", "Lost on defaults", "Net result"],
    "amount": [earned, lost, net],
})
plt.figure(figsize=(8, 5))
colors = [BLUE if v >= 0 else ORANGE for v in q1["amount"]]
bars = plt.bar(q1["item"], q1["amount"] / 1_000_000, color=colors, width=0.6)
plt.axhline(0, color="#999999", linewidth=1)
for bar, v in zip(bars, q1["amount"]):
    y = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, y + (0.6 if y >= 0 else -0.6),
             money(v), ha="center", va="bottom" if y >= 0 else "top",
             fontsize=11)
plt.title("Defaults Wiped Out More Than the Good Loans Earned")
plt.xlabel("Portfolio result")
plt.ylabel("Profit (millions of dollars)")
plt.ylim(-32, 32)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q1_portfolio_profit.png"),
            dpi=150, bbox_inches="tight")
plt.show()
# Finding: Only about 10% of loans defaulted, but they lost about $27M, more
# than the ~$26M the other 90% earned, so the portfolio lost about $1.1M.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Which industries default the most, and which ones lose the bank money?
q2 = df.groupby("industry").agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    net_profit=("profit", "sum"),
).sort_values("default_rate", ascending=False)
print("\nQ2  Default rate and net profit by industry:")
print(q2)

plt.figure(figsize=(9, 5))
colors = [ORANGE if p < 0 else BLUE for p in q2["net_profit"]]
bars = plt.barh(q2.index, q2["default_rate"] * 100, color=colors)
for bar, rate, p in zip(bars, q2["default_rate"], q2["net_profit"]):
    plt.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
             f"{rate:.1%}  ({money(p)})", va="center", fontsize=10)
plt.gca().invert_yaxis()
plt.title("Restaurants Default Most Often: Default Rate by Industry\n"
          "(orange = industry lost money overall; net profit in parentheses)")
plt.xlabel("Default rate (% of loans)")
plt.ylabel("Industry")
plt.xlim(0, 27)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q2_default_rate_by_industry.png"),
            dpi=150, bbox_inches="tight")
plt.show()
# Finding: Restaurants default at about 20%, four times Healthcare's 5%, and
# lost about $4.6M, more than the whole portfolio's net loss.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: How well does credit score predict default, and at what score does a
#     loan stop being profitable?
q3 = df.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    net_profit=("profit", "sum"),
    avg_rate=("interest_rate", "mean"),
)
print("\nQ3  Default rate and net profit by credit score band:")
print(q3)

plt.figure(figsize=(8, 5))
colors = [ORANGE if p < 0 else BLUE for p in q3["net_profit"]]
bars = plt.bar(q3.index.astype(str), q3["default_rate"] * 100, color=colors,
               width=0.6)
for bar, rate, p in zip(bars, q3["default_rate"], q3["net_profit"]):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
             f"{rate:.1%}\n{money(p)}", ha="center", va="bottom", fontsize=10)
plt.title("Lower Credit Scores Default More: Default Rate by Credit Score\n"
          "(orange = band lost money overall; net profit under each rate)")
plt.xlabel("Borrower credit score")
plt.ylabel("Default rate (% of loans)")
plt.ylim(0, 34)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q3_default_rate_by_credit_score.png"),
            dpi=150, bbox_inches="tight")
plt.show()
# Finding: Borrowers under 600 default at about 27% vs about 3% for 750+.
# Every band under 700 lost money; 700 and above is where loans turn a profit.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# Q4: Do higher interest rates make up for the extra risk of default?
q4 = df.groupby("rate_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    net_profit=("profit", "sum"),
    lent=("loan_amount", "sum"),
)
q4["return_on_lent"] = q4["net_profit"] / q4["lent"]
print("\nQ4  Default rate and return by interest rate band:")
print(q4)

plt.figure(figsize=(8, 5))
colors = [BLUE if r >= 0 else ORANGE for r in q4["return_on_lent"]]
bars = plt.bar(q4.index.astype(str), q4["return_on_lent"] * 100,
               color=colors, width=0.6)
plt.axhline(0, color="#999999", linewidth=1)
for bar, r, d in zip(bars, q4["return_on_lent"], q4["default_rate"]):
    y = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, y + (0.3 if y >= 0 else -0.3),
             f"{r:+.1%}\n({d:.0%} default)", ha="center",
             va="bottom" if y >= 0 else "top", fontsize=10)
plt.title("Higher Rates Don't Cover the Risk: Net Return by Interest Rate")
plt.xlabel("Interest rate charged")
plt.ylabel("Net profit as % of money lent")
plt.ylim(-10, 5)
plt.tight_layout()
plt.savefig(os.path.join(CHART_DIR, "q4_return_by_interest_rate.png"),
            dpi=150, bbox_inches="tight")
plt.show()
# Finding: Loans under 8% returned about +2.2% of the money lent, while loans
# at 14%+ returned about -6.7% because a third of them defaulted. The extra
# interest does not cover the extra losses.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv(os.path.join(BASE_DIR, "data", "clean_data.csv"), index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
