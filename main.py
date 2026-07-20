# ==========================================
# DATA ANALYSIS WITH PYTHON
# CODEVEDX Internship Project
# Part 1 - Data Loading & Data Cleaning
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Ignore warnings
import warnings
warnings.filterwarnings("ignore")

# Improve chart appearance
sns.set(style="whitegrid")

# ------------------------------------------
# Load Dataset
# ------------------------------------------

try:
    df = pd.read_csv("dataset/Titanic-Dataset.csv")
    print("Dataset Loaded Successfully!")
except FileNotFoundError:
    print("Dataset not found!")
    exit()

# ------------------------------------------
# Display Dataset
# ------------------------------------------

print("\n========== FIRST 5 ROWS ==========")
print(df.head())

print("\n========== LAST 5 ROWS ==========")
print(df.tail())

# ------------------------------------------
# Dataset Shape
# ------------------------------------------

print("\n========== DATASET SHAPE ==========")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# ------------------------------------------
# Column Names
# ------------------------------------------

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

# ------------------------------------------
# Data Types
# ------------------------------------------

print("\n========== DATA TYPES ==========")
print(df.dtypes)

# ------------------------------------------
# Dataset Information
# ------------------------------------------

print("\n========== DATASET INFO ==========")
df.info()

# ------------------------------------------
# Missing Values
# ------------------------------------------

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# ------------------------------------------
# Missing Value Percentage
# ------------------------------------------

missing_percentage = (df.isnull().sum() / len(df)) * 100

print("\n========== MISSING VALUE % ==========")
print(missing_percentage)

# ------------------------------------------
# Fill Missing Values
# ------------------------------------------

# Age → Median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked → Mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Cabin → Unknown
df["Cabin"] = df["Cabin"].fillna("Unknown")

# ------------------------------------------
# Check Again
# ------------------------------------------

print("\n========== AFTER CLEANING ==========")
print(df.isnull().sum())

# ------------------------------------------
# Duplicate Records
# ------------------------------------------

duplicates = df.duplicated().sum()

print("\nDuplicate Records:", duplicates)

# Remove duplicates
df.drop_duplicates(inplace=True)

print("Dataset Shape After Removing Duplicates:")
print(df.shape)

# ------------------------------------------
# Rename Columns (Optional)
# ------------------------------------------

df.rename(columns={
    "PassengerId":"Passenger_ID",
    "Pclass":"Passenger_Class",
    "SibSp":"Siblings_Spouses",
    "Parch":"Parents_Children"
}, inplace=True)

# ------------------------------------------
# Data Type Conversion
# ------------------------------------------

df["Passenger_Class"] = df["Passenger_Class"].astype("category")
df["Sex"] = df["Sex"].astype("category")
df["Embarked"] = df["Embarked"].astype("category")

# ------------------------------------------
# Check Data Types Again
# ------------------------------------------

print("\n========== UPDATED DATA TYPES ==========")
print(df.dtypes)

# ------------------------------------------
# Save Cleaned Dataset
# ------------------------------------------

df.to_csv("output/cleaned_data.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")

# ------------------------------------------
# Basic Statistics
# ------------------------------------------

print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

# ------------------------------------------
# Numerical Columns
# ------------------------------------------

print("\n========== NUMERICAL COLUMNS ==========")
print(df.select_dtypes(include=np.number).columns)

# ------------------------------------------
# Categorical Columns
# ------------------------------------------

print("\n========== CATEGORICAL COLUMNS ==========")
print(df.select_dtypes(exclude=np.number).columns)

# ------------------------------------------
# Unique Values
# ------------------------------------------

print("\n========== UNIQUE VALUES ==========")

for col in df.columns:
    print(f"{col}: {df[col].nunique()}")

print("\nPart 1 Completed Successfully!")
# ==========================================
# PART 2 - EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

print("\n" + "="*60)
print("PART 2 - EXPLORATORY DATA ANALYSIS")
print("="*60)

# ------------------------------------------
# Mean
# ------------------------------------------

print("\nMean of Numerical Columns")
print(df.select_dtypes(include=np.number).mean())

# ------------------------------------------
# Median
# ------------------------------------------

print("\nMedian of Numerical Columns")
print(df.select_dtypes(include=np.number).median())

# ------------------------------------------
# Mode
# ------------------------------------------

print("\nMode")
print(df.mode().iloc[0])

# ------------------------------------------
# Standard Deviation
# ------------------------------------------

print("\nStandard Deviation")
print(df.select_dtypes(include=np.number).std())

# ------------------------------------------
# Variance
# ------------------------------------------

print("\nVariance")
print(df.select_dtypes(include=np.number).var())

# ------------------------------------------
# Minimum Values
# ------------------------------------------

print("\nMinimum Values")
print(df.select_dtypes(include=np.number).min())

# ------------------------------------------
# Maximum Values
# ------------------------------------------

print("\nMaximum Values")
print(df.select_dtypes(include=np.number).max())

# ------------------------------------------
# Correlation Matrix
# ------------------------------------------

print("\nCorrelation Matrix")

numeric_df = df.select_dtypes(include=np.number)

correlation = numeric_df.corr()

print(correlation)

# ------------------------------------------
# Survival Count
# ------------------------------------------

print("\nSurvival Count")
print(df["Survived"].value_counts())

# ------------------------------------------
# Gender Count
# ------------------------------------------

print("\nGender Count")
print(df["Sex"].value_counts())

# ------------------------------------------
# Passenger Class Count
# ------------------------------------------

print("\nPassenger Class Count")
print(df["Passenger_Class"].value_counts())

# ------------------------------------------
# Embarked Count
# ------------------------------------------

print("\nEmbarked Count")
print(df["Embarked"].value_counts())

# ------------------------------------------
# Average Age by Gender
# ------------------------------------------

print("\nAverage Age by Gender")

print(df.groupby("Sex")["Age"].mean())

# ------------------------------------------
# Average Fare by Passenger Class
# ------------------------------------------

print("\nAverage Fare by Passenger Class")

print(df.groupby("Passenger_Class")["Fare"].mean())

# ------------------------------------------
# Survival Rate by Gender
# ------------------------------------------

print("\nSurvival Rate by Gender (%)")

gender_survival = df.groupby("Sex")["Survived"].mean()*100

print(gender_survival)

# ------------------------------------------
# Survival Rate by Passenger Class
# ------------------------------------------

print("\nSurvival Rate by Passenger Class (%)")

class_survival = df.groupby("Passenger_Class")["Survived"].mean()*100

print(class_survival)

# ------------------------------------------
# Age Groups
# ------------------------------------------

bins = [0,12,19,35,60,100]

labels = ["Child","Teen","Young Adult","Adult","Senior"]

df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels)

print("\nAge Group Count")

print(df["Age_Group"].value_counts())

# ------------------------------------------
# Fare Categories
# ------------------------------------------

fare_bins = [0,20,50,100,600]

fare_labels = ["Low","Medium","High","Premium"]

df["Fare_Category"] = pd.cut(df["Fare"],
                             bins=fare_bins,
                             labels=fare_labels)

print("\nFare Category Count")

print(df["Fare_Category"].value_counts())

# ------------------------------------------
# Outlier Detection using IQR
# ------------------------------------------

Q1 = df["Fare"].quantile(0.25)

Q3 = df["Fare"].quantile(0.75)

IQR = Q3 - Q1

lower = Q1 - 1.5*IQR

upper = Q3 + 1.5*IQR

outliers = df[(df["Fare"] < lower) | (df["Fare"] > upper)]

print("\nNumber of Fare Outliers:", len(outliers))

# ------------------------------------------
# Missing Values Check
# ------------------------------------------

print("\nFinal Missing Values")

print(df.isnull().sum())

# ------------------------------------------
# Save Updated Dataset
# ------------------------------------------

df.to_csv("output/cleaned_eda_dataset.csv", index=False)

print("\nEDA Dataset Saved Successfully")

print("\nPART 2 COMPLETED SUCCESSFULLY")
# ==========================================
# PART 3 - DATA VISUALIZATION
# ==========================================

import os

# Create output folder if it doesn't exist
os.makedirs("output", exist_ok=True)

print("\n" + "="*60)
print("PART 3 - DATA VISUALIZATION")
print("="*60)

# ------------------------------------------
# 1. Survival Count
# ------------------------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="Survived", data=df, palette="Set2")
plt.title("Survival Count")
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Number of Passengers")
plt.tight_layout()
plt.savefig("output/1_survival_count.png")
plt.show()

# ------------------------------------------
# 2. Gender Count
# ------------------------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="Sex", data=df, palette="pastel")
plt.title("Gender Distribution")
plt.tight_layout()
plt.savefig("output/2_gender_distribution.png")
plt.show()

# ------------------------------------------
# 3. Passenger Class
# ------------------------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="Passenger_Class", data=df, palette="Set1")
plt.title("Passenger Class Distribution")
plt.tight_layout()
plt.savefig("output/3_passenger_class.png")
plt.show()

# ------------------------------------------
# 4. Age Distribution
# ------------------------------------------

plt.figure(figsize=(8,5))
sns.histplot(df["Age"], bins=20, kde=True, color="blue")
plt.title("Age Distribution")
plt.tight_layout()
plt.savefig("output/4_age_distribution.png")
plt.show()

# ------------------------------------------
# 5. Fare Distribution
# ------------------------------------------

plt.figure(figsize=(8,5))
sns.histplot(df["Fare"], bins=20, kde=True, color="green")
plt.title("Fare Distribution")
plt.tight_layout()
plt.savefig("output/5_fare_distribution.png")
plt.show()

# ------------------------------------------
# 6. Survival by Gender
# ------------------------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="Sex", hue="Survived", data=df)
plt.title("Survival by Gender")
plt.tight_layout()
plt.savefig("output/6_survival_gender.png")
plt.show()

# ------------------------------------------
# 7. Survival by Passenger Class
# ------------------------------------------

plt.figure(figsize=(6,4))
sns.countplot(x="Passenger_Class", hue="Survived", data=df)
plt.title("Survival by Passenger Class")
plt.tight_layout()
plt.savefig("output/7_survival_class.png")
plt.show()

# ------------------------------------------
# 8. Box Plot - Fare
# ------------------------------------------

plt.figure(figsize=(7,5))
sns.boxplot(y=df["Fare"], color="orange")
plt.title("Fare Box Plot")
plt.tight_layout()
plt.savefig("output/8_fare_boxplot.png")
plt.show()

# ------------------------------------------
# 9. Scatter Plot
# ------------------------------------------

plt.figure(figsize=(8,5))
sns.scatterplot(
    x="Age",
    y="Fare",
    hue="Survived",
    data=df
)

plt.title("Age vs Fare")
plt.tight_layout()
plt.savefig("output/9_age_vs_fare.png")
plt.show()

# ------------------------------------------
# 10. Correlation Heatmap
# ------------------------------------------

plt.figure(figsize=(10,7))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("output/10_heatmap.png")
plt.show()

# ------------------------------------------
# 11. Pie Chart
# ------------------------------------------

plt.figure(figsize=(6,6))

df["Survived"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%",
    labels=["Not Survived","Survived"]
)

plt.ylabel("")
plt.title("Survival Percentage")
plt.tight_layout()
plt.savefig("output/11_survival_pie.png")
plt.show()

# ------------------------------------------
# 12. Violin Plot
# ------------------------------------------

plt.figure(figsize=(8,5))

sns.violinplot(
    x="Passenger_Class",
    y="Age",
    data=df
)

plt.title("Age Distribution by Passenger Class")
plt.tight_layout()
plt.savefig("output/12_violin_plot.png")
plt.show()

print("\nAll Visualizations Generated Successfully!")

print("Images saved inside OUTPUT folder.")
# ==========================================
# PART 4 - STATISTICAL ANALYSIS
# ==========================================

from scipy import stats

print("\n" + "="*60)
print("PART 4 - STATISTICAL ANALYSIS")
print("="*60)

# ------------------------------------------
# Mean
# ------------------------------------------

print("\nMean")
print(df.select_dtypes(include=np.number).mean())

# ------------------------------------------
# Median
# ------------------------------------------

print("\nMedian")
print(df.select_dtypes(include=np.number).median())

# ------------------------------------------
# Mode
# ------------------------------------------

print("\nMode")
print(df.mode().iloc[0])

# ------------------------------------------
# Standard Deviation
# ------------------------------------------

print("\nStandard Deviation")
print(df.select_dtypes(include=np.number).std())

# ------------------------------------------
# Variance
# ------------------------------------------

print("\nVariance")
print(df.select_dtypes(include=np.number).var())

# ------------------------------------------
# Skewness
# ------------------------------------------

print("\nSkewness")
print(df.select_dtypes(include=np.number).skew())

# ------------------------------------------
# Kurtosis
# ------------------------------------------

print("\nKurtosis")
print(df.select_dtypes(include=np.number).kurt())

# ------------------------------------------
# Correlation
# ------------------------------------------

print("\nCorrelation Matrix")

correlation = numeric_df.corr()

print(correlation)

# ------------------------------------------
# Covariance
# ------------------------------------------

print("\nCovariance Matrix")

covariance = numeric_df.cov()

print(covariance)

# ------------------------------------------
# Confidence Interval (Age)
# ------------------------------------------

age = df["Age"]

confidence = 0.95

mean = np.mean(age)

std_error = stats.sem(age)

interval = stats.t.interval(
    confidence,
    len(age)-1,
    loc=mean,
    scale=std_error
)

print("\n95% Confidence Interval for Age")

print(interval)

# ------------------------------------------
# One Sample T-Test
# ------------------------------------------

t_stat, p_value = stats.ttest_1samp(df["Age"], 30)

print("\nOne Sample T-Test")

print("T Statistic :", t_stat)

print("P Value :", p_value)

if p_value < 0.05:
    print("Reject Null Hypothesis")
else:
    print("Fail to Reject Null Hypothesis")

# ------------------------------------------
# Independent T-Test
# ------------------------------------------

male = df[df["Sex"] == "male"]["Fare"]

female = df[df["Sex"] == "female"]["Fare"]

t_stat, p_value = stats.ttest_ind(
    male,
    female,
    nan_policy="omit"
)

print("\nIndependent T-Test (Fare by Gender)")

print("T Statistic :", t_stat)

print("P Value :", p_value)

if p_value < 0.05:
    print("Significant Difference")
else:
    print("No Significant Difference")

# ------------------------------------------
# Chi-Square Test
# ------------------------------------------

contingency = pd.crosstab(
    df["Passenger_Class"],
    df["Survived"]
)

chi2, p, dof, expected = stats.chi2_contingency(contingency)

print("\nChi-Square Test")

print("Chi Square :", chi2)

print("P Value :", p)

print("Degrees of Freedom :", dof)

if p < 0.05:
    print("Passenger Class affects Survival")
else:
    print("Passenger Class does not affect Survival")

# ------------------------------------------
# Z Score
# ------------------------------------------

df["Age_ZScore"] = stats.zscore(df["Age"])

print("\nFirst Five Z-Scores")

print(df["Age_ZScore"].head())

# ------------------------------------------
# Detect Outliers using Z-Score
# ------------------------------------------

outliers = df[np.abs(df["Age_ZScore"]) > 3]

print("\nNumber of Outliers (Z-Score):")

print(len(outliers))

# ------------------------------------------
# Normality Test
# ------------------------------------------

statistic, p = stats.shapiro(df["Age"])

print("\nShapiro-Wilk Test")

print("Statistic :", statistic)

print("P Value :", p)

if p > 0.05:
    print("Age is Normally Distributed")
else:
    print("Age is NOT Normally Distributed")

# ------------------------------------------
# Save Dataset
# ------------------------------------------

df.to_csv(
    "output/final_statistical_dataset.csv",
    index=False
)

print("\nStatistical Dataset Saved Successfully!")

print("\nPART 4 COMPLETED SUCCESSFULLY")
# ==========================================
# PART 5 - REPORTING & INSIGHT GENERATION
# ==========================================

import os

print("\n" + "="*60)
print("PART 5 - REPORTING & INSIGHT GENERATION")
print("="*60)

# Create output folder if it doesn't exist
os.makedirs("output", exist_ok=True)

# ------------------------------------------
# Calculate Key Metrics
# ------------------------------------------

total_passengers = len(df)

survived = int(df["Survived"].sum())

not_survived = total_passengers - survived

survival_rate = (survived / total_passengers) * 100

average_age = df["Age"].mean()

average_fare = df["Fare"].mean()

male_survival = (
    df[df["Sex"] == "male"]["Survived"].mean() * 100
)

female_survival = (
    df[df["Sex"] == "female"]["Survived"].mean() * 100
)

first_class_survival = (
    df[df["Passenger_Class"] == 1]["Survived"].mean() * 100
)

second_class_survival = (
    df[df["Passenger_Class"] == 2]["Survived"].mean() * 100
)

third_class_survival = (
    df[df["Passenger_Class"] == 3]["Survived"].mean() * 100
)

# ------------------------------------------
# Display Summary
# ------------------------------------------

print("\nPROJECT SUMMARY")

print("-" * 50)

print(f"Total Passengers       : {total_passengers}")

print(f"Survived               : {survived}")

print(f"Not Survived           : {not_survived}")

print(f"Overall Survival Rate  : {survival_rate:.2f}%")

print(f"Average Age            : {average_age:.2f}")

print(f"Average Fare           : {average_fare:.2f}")

print("-" * 50)

# ------------------------------------------
# Insights
# ------------------------------------------

insights = []

insights.append("1. Female passengers had a higher survival rate than male passengers.")

insights.append("2. First-class passengers survived more frequently than second and third-class passengers.")

insights.append("3. Most passengers belonged to the Adult and Young Adult age groups.")

insights.append("4. Fare contains several high-value outliers.")

insights.append("5. Passenger class has a strong relationship with survival.")

insights.append("6. Proper data cleaning improved the quality of analysis.")

insights.append("7. Visualizations clearly highlighted important trends.")

insights.append("8. Statistical analysis supported the observed patterns.")

print("\nKEY INSIGHTS")

for item in insights:
    print(item)

# ------------------------------------------
# Recommendations
# ------------------------------------------

recommendations = []

recommendations.append("• Always clean missing values before analysis.")

recommendations.append("• Use visualizations to communicate insights effectively.")

recommendations.append("• Detect and handle outliers carefully.")

recommendations.append("• Perform statistical tests before drawing conclusions.")

recommendations.append("• Store cleaned datasets for future analysis.")

print("\nRECOMMENDATIONS")

for item in recommendations:
    print(item)

# ------------------------------------------
# Generate Report
# ------------------------------------------

report = open("output/report.txt", "w", encoding="utf-8")

report.write("=" * 70 + "\n")
report.write("DATA ANALYSIS WITH PYTHON\n")
report.write("CODEVEDX INTERNSHIP PROJECT REPORT\n")
report.write("=" * 70 + "\n\n")

report.write(f"Total Passengers : {total_passengers}\n")
report.write(f"Survived : {survived}\n")
report.write(f"Not Survived : {not_survived}\n")
report.write(f"Overall Survival Rate : {survival_rate:.2f}%\n")
report.write(f"Average Age : {average_age:.2f}\n")
report.write(f"Average Fare : {average_fare:.2f}\n\n")

report.write("SURVIVAL RATE BY GENDER\n")
report.write(f"Male : {male_survival:.2f}%\n")
report.write(f"Female : {female_survival:.2f}%\n\n")

report.write("SURVIVAL RATE BY PASSENGER CLASS\n")
report.write(f"First Class : {first_class_survival:.2f}%\n")
report.write(f"Second Class : {second_class_survival:.2f}%\n")
report.write(f"Third Class : {third_class_survival:.2f}%\n\n")

report.write("KEY INSIGHTS\n")

for item in insights:
    report.write(item + "\n")

report.write("\nRECOMMENDATIONS\n")

for item in recommendations:
    report.write(item + "\n")

report.write("\nProject Completed Successfully.\n")

report.close()

print("\nReport Generated Successfully!")

# ------------------------------------------
# Save Final Dataset
# ------------------------------------------

df.to_csv(
    "output/final_dataset.csv",
    index=False
)

print("Final Dataset Saved!")

# ------------------------------------------
# Project Completion
# ------------------------------------------

print("\n" + "=" * 60)
print("DATA ANALYSIS PROJECT COMPLETED SUCCESSFULLY")
print("=" * 60)

print("""
Project Modules Completed

✓ Data Loading
✓ Data Cleaning
✓ Exploratory Data Analysis (EDA)
✓ Data Visualization
✓ Statistical Analysis
✓ Report Generation
✓ Insight Generation

Thank You!
""")