import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.ensemble import RandomForestClassifier
from features.feature_engineering import get_processed_data

x_train , x_test , y_train , y_test = get_processed_data()

model = RandomForestClassifier(n_estimators = 200,
                               max_depth = None,
                               class_weight="balanced",
                               min_samples_split=2,
                               min_samples_leaf=1,
                               n_jobs=-1,
                               random_state = 42)

model.fit(x_train , y_train)

y_pred = model.predict(x_test)
y_prob = model.predict_proba(x_test)[: , 1]

# print(y_pred[:5])
# print(y_prob[:5])