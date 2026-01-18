import pandas as pd
import numpy as np
import os
import sys

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "cleaned", "dataset_cleaned.csv")

df = pd.read_csv(DATA_PATH)

y = df["Attrition"]
x = df.drop("Attrition" , axis = 1)

x_train , x_test , y_train , y_test = train_test_split(x , y , test_size = 0.2 , random_state = 42 , stratify = y)

x_train = pd.get_dummies(x_train , drop_first = True)
x_test = pd.get_dummies(x_test , drop_first = True)

x_train , x_test = x_train.align(x_test , join = "left" , axis = 1 , fill_value = 0)

scalar = StandardScaler()
x_train = scalar.fit_transform(x_train)
x_test = scalar.transform(x_test)

# print(x_train.shape, x_test.shape)

def get_processed_data():
    return x_train , x_test , y_train , y_test
