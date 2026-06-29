# ==========================================
# Task 1: Data Cleaning & Preprocessing
# Titanic Dataset
# ==========================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# ------------------------------------------
# Load Dataset
# ------------------------------------------
df = pd.read_csv("train.csv")

# ------------------------------------------
# Explore Dataset
# ------------------------------------------
print("========== First 5 Rows ==========")
print(df.head())

print("\n========== Dataset Information ==========")
df.info()

print("\n========== Statistical Summary ==========")
print(df.describe())

print("\n========== Missing Values ==========")
print(df.isnull().sum())

print("\nDataset Shape:", df.shape)

# ------------------------------------------
# Handle Missing Values
# ------------------------------------------

# Fill missing Age values with mean
df["Age"] = df["Age"].fillna(df["Age"].mean())

# Fill missing Embarked values with mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Drop Cabin column
df.drop("Cabin", axis=1, inplace=True)

print("\n========== Missing Values After Cleaning ==========")
print(df.isnull().sum())

# ------------------------------------------
# Encode Categorical Features
# ------------------------------------------

df["Sex"] = df["Sex"].map({
    "male": 0,
    "female": 1
})

df["Embarked"] = df["Embarked"].map({
    "S": 0,
    "C": 1,
    "Q": 2
})

# ------------------------------------------
# Check Duplicate Rows
# ------------------------------------------

duplicates = df.duplicated().sum()
print("\nDuplicate Rows:", duplicates)

# ------------------------------------------
# Boxplots Before Removing Outliers
# ------------------------------------------

plt.figure(figsize=(6,4))
plt.boxplot(df["Age"].dropna(), vert=False)
plt.title("Age Boxplot (Before Removing Outliers)")
plt.xlabel("Age")
plt.show()

plt.figure(figsize=(6,4))
plt.boxplot(df["Fare"].dropna(), vert=False)
plt.title("Fare Boxplot (Before Removing Outliers)")
plt.xlabel("Fare")
plt.show()

# ------------------------------------------
# Remove Outliers Using IQR Method
# ------------------------------------------

# Age
Q1 = df["Age"].quantile(0.25)
Q3 = df["Age"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Age"] >= lower) & (df["Age"] <= upper)]

# Fare
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

df = df[(df["Fare"] >= lower) & (df["Fare"] <= upper)]

# ------------------------------------------
# Boxplots After Removing Outliers
# ------------------------------------------

plt.figure(figsize=(6,4))
plt.boxplot(df["Age"], vert=False)
plt.title("Age Boxplot (After Removing Outliers)")
plt.xlabel("Age")
plt.show()

plt.figure(figsize=(6,4))
plt.boxplot(df["Fare"], vert=False)
plt.title("Fare Boxplot (After Removing Outliers)")
plt.xlabel("Fare")
plt.show()

# ------------------------------------------
# Standardize Numerical Features
# ------------------------------------------

numerical_features = ["Age", "Fare"]

scaler = StandardScaler()

df[numerical_features] = scaler.fit_transform(df[numerical_features])

print("\n========== Standardized Features ==========")
print(df[numerical_features].head())

# ------------------------------------------
# Histograms After Standardization
# ------------------------------------------

plt.figure(figsize=(6,4))
plt.hist(df["Age"], bins=20)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.show()

plt.figure(figsize=(6,4))
plt.hist(df["Fare"], bins=20)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.show()

# ------------------------------------------
# Final Dataset Information
# ------------------------------------------

print("\n========== Final Dataset ==========")
print(df.head())

print("\n========== Final Dataset Info ==========")
df.info()

print("\n========== Remaining Missing Values ==========")
print(df.isnull().sum())

# ------------------------------------------
# Save Cleaned Dataset
# ------------------------------------------

df.to_csv("cleaned_train.csv", index=False)

print("\n========================================")
print("Data Cleaning & Preprocessing Completed Successfully!")
print("Cleaned dataset saved as 'cleaned_train.csv'")
print("========================================")