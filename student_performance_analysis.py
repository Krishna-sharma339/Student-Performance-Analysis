import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. Load Dataset
df_raw = pd.read_csv("StudentsPerformance.csv", low_memory=False)

# 2. Data Cleaning & Preprocessing
df = df_raw.dropna(subset=["Gender"]).copy()
score_cols = ["Math Score", "Reading_Score", "Writing_Score", "Total_Scores", "Average_Scores"]
for col in score_cols:
    df[col] = pd.to_numeric(df[col])

print("Dataset Shape:", df.shape)
print("Missing Values:\n", df.isnull().sum())
print("Duplicate Rows:", df.duplicated().sum())

# 3. Descriptive Statistics & Key Metrics
print("\nDescriptive Statistics:\n", df[score_cols].describe())
pass_rate = (df["Average_Scores"] >= 40).mean() * 100
perf_gap = df["Average_Scores"].max() - df["Average_Scores"].min()
print(f"Overall Mean Score: {df['Average_Scores'].mean():.2f}")
print(f"Performance Gap: {perf_gap:.2f}")
print(f"Pass Rate (>=40): {pass_rate:.2f}%")

# 4. Group-wise Comparisons
for col in ["Gender", "Race_Ethnicity", "Parental_Education", "Lunch", "Test Prep Course"]:
    print(f"\n--- Average Scores by {col} ---")
    print(df.groupby(col)[["Math Score", "Reading_Score", "Writing_Score", "Average_Scores"]].mean().round(2))

# 5. Visualizations
# Fig 1: Distribution of Overall Average Scores
plt.figure(figsize=(8, 4))
plt.hist(df["Average_Scores"], bins=20, color="#1f6feb", edgecolor="#0d3b66")
plt.axvline(df["Average_Scores"].mean(), color="red", linestyle="--", label=f"Mean: {df['Average_Scores'].mean():.2f}")
plt.title("Distribution of Overall Average Scores")
plt.xlabel("Average Score")
plt.ylabel("Number of Students")
plt.legend()
plt.tight_layout()
plt.savefig("distribution_average_scores.png")

# Fig 2: Subject-wise Score Boxplot
plt.figure(figsize=(8, 4))
sns.boxplot(data=df[["Math Score", "Reading_Score", "Writing_Score"]])
plt.title("Subject-wise Score Distribution")
plt.ylabel("Exam Score")
plt.tight_layout()
plt.savefig("subject_wise_boxplot.png")

# Fig 3: Correlation Heatmap
plt.figure(figsize=(7, 5))
sns.heatmap(df[score_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap of Student Exam Scores")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")

print("\nAnalysis and visualizations completed successfully!")
