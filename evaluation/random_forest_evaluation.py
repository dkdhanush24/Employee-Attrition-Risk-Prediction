import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from models.random_forest_training import y_test , y_pred , y_prob
from sklearn.metrics import confusion_matrix , roc_auc_score , classification_report

if __name__ == "main" :
    cm = confusion_matrix(y_test , y_pred)
    print("Confusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test , y_pred))

    roc_auc = roc_auc_score(y_test , y_pred)
    print("\nROC_AUC is " , roc_auc)

rf_metrics = { "Model" : "Random Forest Classifier" ,
                 "Recall" : 0.09,
                 "Precision" : 0.67 ,
                 "Roc_auc" : 0.53
                 }