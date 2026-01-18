Employee Attrition Risk Prediction
Overview

This project explores employee attrition risk prediction using supervised machine learning on structured HR data.
The goal is to study attrition patterns and model behavior, not to build a production or decision-making system.

The focus is on classification modeling, evaluation metrics, and trade-offs in an HR analytics context.

Problem Description

Employee attrition is treated as a binary classification problem:

Target: Attrition (Yes / No)

Objective: Estimate the likelihood of attrition based on historical employee attributes

This project is intended as a learning and experimentation exercise in applied machine learning.

Dataset

IBM HR Analytics – Employee Attrition & Performance

Publicly available HR dataset

Structured, tabular format

Contains demographic, job-related, and work-life features

Models Used
Logistic Regression

Used as a baseline classification model

Provides probability outputs

Helps understand feature influence and class imbalance effects

Random Forest Classifier

Used as a non-linear comparison model

Captures interactions between features

Highlights performance trade-offs versus simpler models

Evaluation Metrics

Because the dataset is imbalanced, model performance is evaluated using:

Confusion Matrix

Precision

Recall

F1-score

ROC-AUC

Accuracy alone is not considered sufficient for evaluation.

Project Structure
employee-attrition-risk-prediction/
│
├── data/               # Raw and cleaned datasets
├── data_cleaning/      # Data preprocessing logic
├── features/           # Feature preparation and encoding
├── models/             # Model training scripts
├── evaluation/         # Evaluation and metrics calculation
├── main.py             # Runs model comparison
└── README.md

Scope and Intent

This project is not production-ready

No deployment or real-time inference

No automated decision-making

Intended for learning, experimentation, and comparison

Known Limitations

Based on historical data only

Potential bias in source data

No validation on external datasets

Results should not be used for real HR decisions

How to Run
python main.py


This executes model evaluation and prints a comparison summary.

Summary

This project demonstrates:

Framing a classification problem

Applying multiple models



Understanding trade-offs in imbalanced classification

Nothing more. Nothing less.
