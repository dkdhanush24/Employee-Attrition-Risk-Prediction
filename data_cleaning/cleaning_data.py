import pandas as pd
import numpy as np

df = pd.read_csv("../data/raw/IBM Employee Attrition.csv")

print(df.columns)
print(df.dtypes)

sum1 = df.isna().sum()
print((sum1 // len(df)) * 100 )

print(df["Age"].value_counts())
print(df["Attrition"].value_counts())
print(df["BusinessTravel"].value_counts())
print(df["DailyRate"].value_counts())
print(df["Department"].value_counts())
print(df["DistanceFromHome"].value_counts())
print(df["Education"].value_counts())
print(df["EducationField"].value_counts())
print(df["EmployeeCount"].value_counts())
print(df["EmployeeNumber"].value_counts())
print(df["EnvironmentSatisfaction"].value_counts())
print(df["Gender"].value_counts())
print(df["HourlyRate"].value_counts())
print(df["JobInvolvement"].value_counts())
print(df["JobLevel"].value_counts())
print(df["JobRole"].value_counts())
print(df["JobSatisfaction"].value_counts())
print(df["MaritalStatus"].value_counts())
print(df["MonthlyIncome"].value_counts())
print(df["MonthlyRate"].value_counts())
print(df["NumCompaniesWorked"].value_counts())
print(df["Over18"].value_counts())
print(df["OverTime"].value_counts())
print(df["PercentSalaryHike"].value_counts())
print(df["PerformanceRating"].value_counts())
print(df["RelationshipSatisfaction"].value_counts())
print(df["StandardHours"].value_counts())
print(df["StockOptionLevel"].value_counts())
print(df["TotalWorkingYears"].value_counts())
print(df["TrainingTimesLastYear"].value_counts())
print(df["WorkLifeBalance"].value_counts())
print(df["YearsAtCompany"].value_counts())
print(df["YearsInCurrentRole"].value_counts())
print(df["YearsSinceLastPromotion"].value_counts())
print(df["YearsWithCurrManager"].value_counts())

# No missing values found 

df = df.drop_duplicates(subset=["EmployeeNumber"])

df = df.drop(columns=["EmployeeNumber" , "EmployeeCount" , "Over18" , "StandardHours"])
print("DROPPED")

df["Attrition"] = df["Attrition"].map({"Yes" : 1 , "No" : 0})
df = df.dropna()

df.to_csv("../data/cleaned/dataset_cleaned.csv")