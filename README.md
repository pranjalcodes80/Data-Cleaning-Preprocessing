# Task 1 - Data Cleaning & Preprocessing



## 📌 Project Overview

This project demonstrates the complete data cleaning and preprocessing workflow on the Titanic dataset. The objective is to prepare the raw dataset for machine learning by handling missing values, encoding categorical features, removing outliers, and standardizing numerical features.

## 📂 Dataset

* Dataset: Titanic (`train.csv`)
* Source: Kaggle Titanic Dataset

## 🛠 Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn

## 📋 Preprocessing Steps

1. Imported the dataset.
2. Explored the dataset using:

   * `head()`
   * `info()`
   * `describe()`
   * `isnull().sum()`
3. Filled missing values:

   * `Age` → Mean
   * `Embarked` → Mode
4. Removed the `Cabin` column because it contained many missing values.
5. Encoded categorical features:

   * `Sex`
   * `Embarked`
6. Checked for duplicate rows.
7. Visualized outliers using boxplots.
8. Removed outliers using the IQR (Interquartile Range) method.
9. Standardized numerical features (`Age` and `Fare`) using `StandardScaler`.
10. Saved the cleaned dataset as `cleaned_train.csv`.

## 📁 Project Structure

Task 1/

* train.csv
* cleaned_train.csv
* preprocessing.py
* README.md

## ▶️ How to Run

1. Install the required libraries:

pip install pandas numpy matplotlib scikit-learn

2. Run the preprocessing script:

python preprocessing.py

## 📊 Output

* Cleaned Titanic dataset (`cleaned_train.csv`)
* Boxplots before and after outlier removal
* Standardized numerical features
* Dataset ready for machine learning

## 👨‍💻 Author

Pranjal Girish Phad

College of Computer Science and Information Technology, Latur

BVOC (PSSD) - Semester V
