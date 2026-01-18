import sys
import os

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from sklearn.metrics import confusion_matrix , roc_auc_score , classification_report
from models.logistic_regression_training import y_pred , y_prob , y_test

if __name__ == "main" :

    cm = confusion_matrix(y_test , y_pred)
    print("Confusion Matrix")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test , y_pred))

    roc_auc = roc_auc_score(y_test , y_pred)
    print("\nROC-AUC Score:", roc_auc)

lr_metrics = { "Model" : "Logistic Regression" ,
                 "Recall" : 0.62 ,
                 "Precision" : 0.34 ,
                 "Roc_auc" : 0.69
                 }