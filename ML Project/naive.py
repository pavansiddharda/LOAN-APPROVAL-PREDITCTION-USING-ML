#!/usr/bin/env python3
"""
Naive Bayes (categorical + Gaussian) - updated to predict both train & test

Outputs:
 - trained_naive_bayes.csv
 - test_naive_bayes.csv (if test_cleaned.csv present)

Assumes train_cleaned.csv and optionally test_cleaned.csv exist.
"""
import os
import math
import numpy as np
import pandas as pd
from collections import Counter

# ---------------- utilities ----------------
def safe_log(x):
    return math.log(x) if x > 0 else -1e10

def gaussian_pdf(x, mu, sigma):
    coef = 1.0 / (math.sqrt(2 * math.pi) * sigma)
    exponent = math.exp(-((x - mu) ** 2) / (2 * sigma ** 2))
    return coef * exponent

def majority_class(y):
    if len(y) == 0:
        return 0
    return Counter(y).most_common(1)[0][0]

# ---------------- safe conversions ----------------
def safe_prepare_dfs(train_df, test_df):
    # simple mapping for Dependents etc.
    if 'Dependents' in train_df.columns:
        train_df['Dependents'] = train_df['Dependents'].replace({'3+': 3, '3 +': 3})
    if test_df is not None and 'Dependents' in test_df.columns:
        test_df['Dependents'] = test_df['Dependents'].replace({'3+': 3, '3 +': 3})

    mapping_list = [
        ('Gender', {'Male':1,'Female':0}),
        ('Married', {'Yes':1,'No':0}),
        ('Education', {'Graduate':1,'Not Graduate':0}),
        ('Self_Employed', {'Yes':1,'No':0}),
        ('Property_Area', {'Rural':0,'Semiurban':1,'Urban':2}),
    ]
    for col, mp in mapping_list:
        if col in train_df.columns:
            train_df[col] = train_df[col].map(mp).where(train_df[col].isin(mp.keys()), train_df[col])
        if test_df is not None and col in test_df.columns:
            test_df[col] = test_df[col].map(mp).where(test_df[col].isin(mp.keys()), test_df[col])

    # coerce numeric columns using train medians
    cols = [c for c in train_df.columns if c not in ('Loan_ID','Loan_Status')]
    medians = {}
    for c in cols:
        s = pd.to_numeric(train_df[c], errors='coerce')
        med = s.median()
        if pd.isna(med):
            med = 0.0
        train_df[c] = s.fillna(med)
        medians[c] = med
        if test_df is not None and c in test_df.columns:
            test_df[c] = pd.to_numeric(test_df[c], errors='coerce').fillna(med)
    return train_df, test_df

# ---------------- Naive Bayes ----------------
def train_naive_bayes(train_df, feature_cols):
    X = train_df[feature_cols]
    y = train_df['Loan_Status'].astype(int).to_numpy()

    total = len(y)
    prior0 = np.sum(y == 0) / total
    prior1 = np.sum(y == 1) / total

    # detect categorical and numeric
    cat_cols = []
    num_cols = []
    for col in feature_cols:
        # treat object dtype or small unique count as categorical
        if X[col].dtype == object or X[col].nunique() <= 10:
            cat_cols.append(col)
        else:
            num_cols.append(col)

    # categorical likelihoods with Laplace smoothing
    cat_likelihoods = {}
    for col in cat_cols:
        uniq_vals = train_df[col].dropna().unique()
        for cls in [0,1]:
            rows = train_df[train_df['Loan_Status'] == cls]
            total_r = len(rows)
            K = len(uniq_vals)
            probs = {}
            for v in uniq_vals:
                probs[v] = (np.sum(rows[col] == v) + 1) / (total_r + K)
            cat_likelihoods[(col, cls)] = probs

    # gaussian params for numeric
    gaussian_params = {}
    for col in num_cols:
        for cls in [0,1]:
            vals = train_df[train_df['Loan_Status'] == cls][col].astype(float).dropna().to_numpy()
            if len(vals) == 0:
                mu, sigma = 0.0, 1.0
            else:
                mu = float(np.mean(vals))
                sigma = float(np.std(vals, ddof=0))
                if sigma == 0:
                    sigma = 1e-6
            gaussian_params[(col, cls)] = (mu, sigma)

    return {
        'priors': (prior0, prior1),
        'cat_cols': cat_cols,
        'num_cols': num_cols,
        'cat_likelihoods': cat_likelihoods,
        'gaussian_params': gaussian_params,
        'feature_cols': feature_cols
    }

def nb_predict_row(model, row):
    prior0, prior1 = model['priors']
    logp0 = math.log(prior0 + 1e-12)
    logp1 = math.log(prior1 + 1e-12)
    for col in model['cat_cols']:
        val = row[col]
        p0 = model['cat_likelihoods'].get((col,0), {}).get(val, 1e-6)
        p1 = model['cat_likelihoods'].get((col,1), {}).get(val, 1e-6)
        logp0 += safe_log(p0)
        logp1 += safe_log(p1)
    for col in model['num_cols']:
        try:
            xval = float(row[col])
        except:
            xval = 0.0
        mu0, s0 = model['gaussian_params'].get((col,0), (0.0,1.0))
        mu1, s1 = model['gaussian_params'].get((col,1), (0.0,1.0))
        p0 = gaussian_pdf(xval, mu0, s0)
        p1 = gaussian_pdf(xval, mu1, s1)
        logp0 += safe_log(p0 + 1e-12)
        logp1 += safe_log(p1 + 1e-12)
    return 1 if logp1 > logp0 else 0

# ---------------- main ----------------
def main():
    train_path = "train_cleaned.csv"
    test_path = "test_cleaned.csv"
    if not os.path.exists(train_path):
        raise FileNotFoundError("train_cleaned.csv not found")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else None

    train_out = train_df.copy()
    test_out = test_df.copy() if test_df is not None else None

    train_df_prep, test_df_prep = safe_prepare_dfs(train_df.copy(), test_df.copy() if test_df is not None else None)

    if 'Loan_Status' not in train_df_prep.columns:
        raise KeyError("Loan_Status missing in train_cleaned.csv")

    feature_cols = [c for c in train_df_prep.columns if c not in ('Loan_ID','Loan_Status')]

    # ensure test has columns
    if test_df_prep is not None:
        for c in feature_cols:
            if c not in test_df_prep.columns:
                test_df_prep[c] = 0.0

    # Train NB
    model = train_naive_bayes(train_df_prep, feature_cols)
    # predict on train
    nb_train_preds = []
    for _, row in train_df_prep[feature_cols].iterrows():
        nb_train_preds.append(nb_predict_row(model, row))
    nb_train_preds = np.array(nb_train_preds)
    train_acc = (nb_train_preds == train_df_prep['Loan_Status'].astype(int).to_numpy()).mean() * 100
    print(f"Naive Bayes training accuracy: {train_acc:.2f}%")

    train_out['Loan_Status_Predicted'] = ['Y' if v==1 else 'N' for v in nb_train_preds]
    train_out.to_csv("trained_naive_bayes.csv", index=False)
    print("Saved trained_naive_bayes.csv")

    # test predictions
    if test_df_prep is not None:
        nb_test_preds = []
        for _, row in test_df_prep[feature_cols].iterrows():
            nb_test_preds.append(nb_predict_row(model, row))
        nb_test_preds = np.array(nb_test_preds)
        test_out['Loan_Status_Predicted'] = ['Y' if v==1 else 'N' for v in nb_test_preds]
        test_out.to_csv("test_naive_bayes.csv", index=False)
        print("Saved test_naive_bayes.csv")
    else:
        print("No test file found; skipped test predictions.")

if __name__ == "__main__":
    main()
