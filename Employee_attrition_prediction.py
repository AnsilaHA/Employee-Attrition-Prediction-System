# ----------Import Libraries----------
import pandas as pd
import numpy as np
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report
import pickle
#----------Dataset Creation-----------------
data={
    "EmployeeID": [
        'E101','E102','E103','E104','E105','E106','E107','E108','E109','E110'
    ],
    "Gender": [
        "Male", "Female", "Male", "Female", np.nan,"Female", "Male", "Female", "Male", "Female"
    ],
    "Age": [
        25, 32, 45, 29, 35,41, 23, 38,np.nan, 27
    ],
    "Department": [
        "HR", "IT", "Finance", "Marketing", "Sales","IT", "IT", "Finance", "Marketing", "Marketing"
    ],
    "Job_Role": [
        "HR Executive", "Software Engineer", "Accountant","Marketing Manager", "Sales Executive",
        "Data Analyst", "Recruiter", "Financial Analyst","Sales Manager", "SEO Specialist"
    ],
    "Monthly_Salary": [
        35000, 60000, 75000, 50000, 45000,65000, 30000, 70000, 80000, 40000
    ],
    "Years_Experience": [
        2, 5, 12, 4, 7,10, 1, 8, 15, 3
    ],
    "Work_Hours_Per_Week": [
        40, 45, 50, 42, 48,44, 38, 46, 52, 41
    ],
    "Overtime": [
        "Yes", "No", "Yes", "No", np.nan,"No", "No", "Yes", "Yes", "No"
    ],
    "Job_Satisfaction": [
        3, 4, 2, 5, 3,4, 5, 2, 1, 4
    ],
    "Distance_From_Home": [
        5, 12, 20, 8, 15,10, 3, 18, 25, 6
    ],
    "Promotion_Last_5_Years": [
        0, 1, 2, 1, 0, 2, 0, 1, 3, 0
    ],
    "Training_Hours": [
        20, 35, 15, 40, 25,30, 18, 22, 12, 28
    ],
    "Attrition": [
        1, 0, 1, 0, 1,0, 0, 1, 1, 0
    ]
}
df=pd.DataFrame(data)
df.to_csv("Employee_Attrition.csv",index=False)
print("Dataset Created Successfully")

#load dataset
df=pd.read_csv("Employee_Attrition.csv")
print(df.head())

# ------------Data Understanding-------------
# # Shape(rows and columns)
print("\nShape of the dataset:\n",df.shape)
#Column names
print("\nColumns names:\n",df.columns)
#infformation
print("\nDataset Information:\n")
print(df.info())
#Statistical summary
print("\nStatistical Summary:\n",df.describe())

#------------Data Cleaning------------------
#check missing values
print("\nMissing Value:\n",df.isnull().sum())
# check duplicate values
print("\nDuplicate values:\n",df.duplicated().sum())

#handle missing values
df["Gender"]=df["Gender"].fillna(df["Gender"].mode()[0])
df["Age"]=df["Age"].fillna(df["Age"].mean())
print(df)
#check Datatypes
print("\nDataTypes:\n",df.dtypes)
#convert datatypes
df["Age"]=df["Age"].astype(int)
df["Monthly_Salary"]=df["Monthly_Salary"].astype(float)
print(df.dtypes)

#------------SQL INTEGRATION--------------
conn=sqlite3.connect("Emp_Attrition.db")
df.to_sql("Employee_Attrition",
          conn,
          if_exists="replace",
          index=False
          )
print("\nData stored in SQL Database.")

#SQL Queries
#Average Salary By department
query=""" 
    SELECT DEPARTMENT,AVG(Monthly_Salary) FROM Employee_Attrition GROUP BY Department;
"""
result=pd.read_sql(query,conn)
print("\nAverage Salary By department:")
print(result)

#Employee working Overtime
query1="""
    SELECT * FROM Employee_Attrition WHERE Overtime='Yes';
"""
result1=pd.read_sql(query1,conn)
print("\nEmployee working Overtime:")
print(result1)

#Attrition count by department:
query2="""
    SELECT Department,count(*) AS Attrition_Count FROM Employee_Attrition WHERE Attrition=1 GROUP BY Department;
"""
result2=pd.read_sql(query2,conn)
print("\nAttrition count by department:")
print(result2)

# #------------EDA Task---------------
# #Histogram
plt.figure(figsize=(6,5))
sns.histplot(df["Monthly_Salary"])
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Frequency")
plt.show()

#Count Plot
plt.figure(figsize=(6,5))
sns.countplot(x=df["Department"])
plt.title("Employee By deparment")
plt.xlabel("Employees")
plt.ylabel("count")
plt.show()

#scatterplot
plt.figure(figsize=(6,5))
sns.scatterplot(x=df["Years_Experience"],y=df["Monthly_Salary"])
plt.title("Experience vs Salary")
plt.xlabel("Experience")
plt.ylabel("salary")
plt.show()

#Heatmap
plt.figure(figsize=(6,5))
sns.heatmap(df.corr(numeric_only=True),annot=True,cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

#Boxplot
plt.figure(figsize=(7,4))
sns.boxplot(
    x=df["Department"],
    y=df["Monthly_Salary"]
)
plt.title("Salary Distribution by Department")
plt.xlabel("Department")
plt.ylabel("Monthly Salary")
plt.show()

#--------------Statistics Tasks----------------
print("\nAverage Salary:",df["Monthly_Salary"].mean())
print("\nMedian of MOnthly salary:",df["Monthly_Salary"].median())
print("\nDepartment Appears most:\n",df["Department"].mode())
print("\nStandard Deviation:\n",df.std(numeric_only=True))
correlation = df.corr(numeric_only=True)["Attrition"].sort_values(ascending=False)
print("\nHighest Correlation with Attrition:")
print(correlation)

#--------------Outlier detection-------------
Q1 = df["Monthly_Salary"].quantile(0.25)
Q3 = df["Monthly_Salary"].quantile(0.75)
IQR = Q3 - Q1
lower_limit = Q1 - 1.5 * IQR
upper_limit = Q3 + 1.5 * IQR
print("\nLower Limit :", lower_limit)
print("Upper Limit :", upper_limit)
outliers = df[
    (df["Monthly_Salary"] < lower_limit) |
    (df["Monthly_Salary"] > upper_limit)
]
print("Outliers:")
print(outliers)

#--------------Feature Engineering--------------
df['Experience_level']=pd.cut(
    df["Years_Experience"],
    bins=[0,3,8,float('inf')],
    labels=["Junior", "Mid", "Senior"]
)
df["Salary_Per_Year"]=(df["Monthly_Salary"]/df["Years_Experience"])
print("\nFeture Engineered columns")
print(df[["Years_Experience","Experience_level","Salary_Per_Year"]])

#-----------Machine learning----------------
#feaure and Target
X=df.drop(columns=["Attrition"])
y=df["Attrition"]

#Separating numerical and categorical columns
numerical_columns=X.select_dtypes(include=["int64","float64"]).columns
categorical_columns=X.select_dtypes(include=["object","category"]).columns
print("Numerical Columns:",numerical_columns)
print("\nCategorical Columns:",categorical_columns)

#----------------Preprocessing------------------
#Applying OneHotEncoder and StandardScaler
preprocessor=ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_columns
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns
        )
    ]
)
print(preprocessor)

#Train Test Split
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42)

#RAndom Forest Classifier
rf_model=Pipeline(
    steps=[
        ("prerocessor",preprocessor),
        ("classifier",
         RandomForestClassifier(
             n_estimators=100,
             random_state=42
         )
         )
    ]
)
rf_model.fit(X_train,y_train)
print("\nRandom Forest Model Trained.")
rf_pred=rf_model.predict(X_test)
print("\nRandom Forest Predictions:")
print(rf_pred)
print("\n Random forest Accuracy:")
print("Accuracy:",accuracy_score(y_test,rf_pred))
print("Precision :",precision_score(y_test,rf_pred))
print("Recall :",recall_score(y_test,rf_pred))
print("F1 Score :",f1_score(y_test,rf_pred))

#confusion matrix
cm = confusion_matrix(y_test, rf_pred)
print(cm)
sns.heatmap(cm,annot=True,fmt="d")
plt.title("Confusion Matrix(Random forest)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
print("Classification Report:\n",classification_report( y_test,rf_pred))

#XGBoost
xgb_model=Pipeline(
    steps=[
        ("prerocessor",preprocessor),
        ("classifier",
         XGBClassifier(
             n_estimators=100,
             learning_rate=0.1,
             max_depth=4,
             random_state=42
         )
         )
    ]
)
xgb_model.fit(X_train,y_train)
print("\nXGB Model Trained.")
xgb_pred=xgb_model.predict(X_test)
print("\nXGB Predictions:")
print(xgb_pred)
print("\nXGB Accuracy:")
print("Accuracy:",accuracy_score(y_test,xgb_pred))
print("Precision :",precision_score(y_test,xgb_pred))
print("Recall :",recall_score(y_test,xgb_pred))
print("F1 Score :",f1_score(y_test,xgb_pred))

#confusion matrix
cm = confusion_matrix(y_test, xgb_pred)
print(cm)
sns.heatmap(cm,annot=True,fmt="d")
plt.title("Confusion Matrix(XGBoost)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
print("Classification Report:",classification_report( y_test,xgb_pred))

#-----Feature importance----
#finding top 10 features
feature_names = preprocessor.get_feature_names_out()
importance = rf_model.named_steps["classifier"].feature_importances_

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)
print("Top 10 feature importance ")
print(feature_importance.head(10))

#--------------Model saving---------------
pickle.dump(rf_model,open("attrition_prediction.pkl","wb"))
print("Model saved successfully.")
model = pickle.load(
    open("attrition_prediction.pkl","rb")
    )
print("\nModel Loaded Successfully.")

#-------------New employee prediction----------------
new_employee = pd.DataFrame({
    "EmployeeID": ["E111"],
    "Gender": ["Male"],
    "Age": [34],
    "Department": ["IT"],
    "Job_Role": ["Software Engineer"],
    "Monthly_Salary": [45000],
    "Years_Experience": [5],
    "Work_Hours_Per_Week": [48],
    "Overtime": ["Yes"],
    "Job_Satisfaction": [2],
    "Distance_From_Home": [18],
    "Promotion_Last_5_Years": [0],
    "Training_Hours": [20],
    "Experience_level": ["Mid"],
    "Salary_Per_Year": [45000 / 5]
})

# Predict
prediction = rf_model.predict(new_employee)
print("\nPrediction Result:")
if prediction[0] == 1:
    print("Employee likely to leave the company")
else:
    print("Employee likely to stay in the company")

#------------------Repoting-------------------
print("\n-------EMPLOYEE ATTRITION REPORT -------")
print("\nTotal Employees :", len(df))
print("\nEmployees Likely to Leave :",df["Attrition"].sum())
print("\nEmployees Likely to Stay :",len(df) - df["Attrition"].sum())
print("\nRandom Forest Accuracy :",accuracy_score(y_test, rf_pred))
print("\nXGBoost Accuracy :",accuracy_score(y_test, xgb_pred))
print("\nTop Important Features:")
print(feature_importance.head(5))

print("\nBusiness Insights:") 
print("1. Employees working overtime are more likely to leave.")
print("2. Low salary employees leave more")
print("3. Job satisfaction strongly affects employee retention.")
print("4. Promotions help reduce attrition.")
print("5. Experienced employees tend to stay longer.")
print("6. HR can identify high-risk employees using ML predictions.")