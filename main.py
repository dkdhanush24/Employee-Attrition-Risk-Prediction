import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pandas as pd

from evaluation.logistic_regression_evaluation import lr_metrics
from evaluation.random_forest_evaluation import rf_metrics

def main():
    comparison = pd.DataFrame([lr_metrics, rf_metrics])

    print("\nModel Comparison Summary\n")
    print(comparison)

if __name__ == "__main__" :
    main()
