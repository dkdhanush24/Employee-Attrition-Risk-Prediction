import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


from features.feature_engineering import get_processed_data
from sklearn.linear_model import LogisticRegression

x_train , x_test , y_train , y_test = get_processed_data()

model = LogisticRegression(max_iter = 1000 , random_state = 42 , class_weight = "balanced")

model.fit(x_train , y_train)

y_pred = model.predict(x_test)
y_prob = model.predict_proba(x_test)[: , 1]

# print(y_pred[:5])
# print(y_prob[:5])
