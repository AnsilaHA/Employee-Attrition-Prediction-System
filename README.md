# Employee-Attrition-Prediction-System
Employee Attrition Prediction System uses Python, SQL, and Machine Learning to predict employee turnover. It includes data cleaning, EDA, feature engineering, statistical analysis, Random Forest and XGBoost models, model evaluation, and Pickle-based deployment to help HR identify employees at risk of leaving and improve retention.
# Employee Attrition Prediction System

## Project Overview

The Employee Attrition Prediction System is a Data Science and Machine Learning project that predicts whether an employee is likely to leave an organization. The project performs data analysis, feature engineering, visualization, SQL integration, machine learning model training, and prediction of employee attrition.

## Objectives

* Analyze employee-related data.
* Identify factors influencing employee attrition.
* Build machine learning models to predict employee turnover.
* Generate business insights for employee retention.

## Technologies Used

* Python
* Pandas
* NumPy
* SQLite
* Matplotlib
* Seaborn
* Scikit-Learn
* XGBoost
* Pickle

## Dataset Features

* EmployeeID
* Gender
* Age
* Department
* Job Role
* Monthly Salary
* Years of Experience
* Work Hours Per Week
* Overtime
* Job Satisfaction
* Distance From Home
* Promotion Last 5 Years
* Training Hours
* Attrition

## Project Workflow

### 1. Dataset Creation

Generated employee data containing demographic, job-related, and performance attributes.

### 2. Data Cleaning

* Missing value handling
* Data type conversion
* Duplicate checking

### 3. SQL Integration

Stored employee data in SQLite database and performed analytical queries.

### 4. Exploratory Data Analysis (EDA)

Visualizations created:

* Salary Distribution Histogram
* Department-wise Employee Count
* Experience vs Salary Scatter Plot
* Correlation Heatmap
* Salary Distribution Box Plot

### 5. Statistical Analysis

* Mean
* Median
* Mode
* Standard Deviation
* Correlation Analysis

### 6. Feature Engineering

Created:

* Experience Level
* Salary Per Year

### 7. Machine Learning Models

* Random Forest Classifier
* XGBoost Classifier

### 8. Model Evaluation

Evaluation Metrics:

* Accuracy
* Precision
* Recall
* F1 Score
* Confusion Matrix
* Classification Report

### 9. Model Persistence

Saved the trained model using Pickle for future predictions.

### 10. Employee Attrition Prediction

Predicts whether a new employee is likely to:

* Stay in the company
* Leave the company

## Business Insights

* Employees working overtime are more likely to leave.
* Low job satisfaction increases attrition risk.
* Promotions help improve employee retention.
* Employee experience influences turnover behavior.
* Machine learning can help HR identify high-risk employees.

## Files Included

* Employee_attrition_prediction.py
* Employee_Attrition.csv
* Emp_Attrition.db
* attrition_prediction.pkl
* requirements.txt

## Future Enhancements

* Streamlit Dashboard
* Real-world HR Dataset
* Cloud Deployment
* Automated Reporting
* Advanced Machine Learning Models
