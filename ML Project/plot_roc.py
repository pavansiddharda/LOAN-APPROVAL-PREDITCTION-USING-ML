#!/usr/bin/env python3
"""
plot_roc.py

Plots ROC curves for Logistic (Logistic_Prob) and RF (RF_Prob) on train & test (if labels present).
Saves images: roc_logistic_train.png, roc_rf_train.png, etc.
"""
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

def plot_one(y_true, probs, model_name, split):
    fpr, tpr, _ = roc_curve(y_true, probs)
    a = auc(fpr, tpr)
    plt.figure(figsize=(6,5))
    plt.plot(fpr, tpr, label=f'AUC = {a:.4f}')
    plt.plot([0,1],[0,1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name} ({split})')
    plt.legend(loc='lower right')
    fname = f'roc_{model_name.lower().replace(" ","_")}_{split}.png'
    plt.savefig(fname, bbox_inches='tight')
    plt.close()
    print(f"Saved {fname} (AUC={a:.4f})")

def try_plot(file_path, prob_col, pred_name_prefix):
    if not os.path.exists(file_path):
        print(f"{file_path} not found; skipping.")
        return
    df = pd.read_csv(file_path)
    if 'Loan_Status' not in df.columns:
        print(f"{file_path} has no Loan_Status column (no labels); skipping ROC.")
        return
    if prob_col not in df.columns:
        print(f"{prob_col} not in {file_path}; skipping.")
        return
    y_true = df['Loan_Status'].map(lambda x: 1 if str(x).strip().upper() in ['Y','1','YES','TRUE'] else 0).to_numpy()
    probs = df[prob_col].fillna(0).to_numpy()
    plot_one(y_true, probs, pred_name_prefix, 'train' if 'train' in file_path else 'test')

def main():
    # Logistic: check expected files
    if os.path.exists('logistic_train_output.csv'):
        try_plot('logistic_train_output.csv', 'Logistic_Prob', 'Logistic')
    if os.path.exists('logistic_test_output.csv'):
        try_plot('logistic_test_output.csv', 'Logistic_Prob', 'Logistic')

    # Random Forest
    if os.path.exists('comparison_with_rf.csv'):
        try_plot('comparison_with_rf.csv', 'RF_Prob', 'RandomForest')
    if os.path.exists('comparison_test_with_rf.csv'):
        try_plot('comparison_test_with_rf.csv', 'RF_Prob', 'RandomForest')

if __name__ == "__main__":
    main()
