#!/usr/bin/env python3
"""
Manual Logistic Regression with probability output.

Produces:
 - logistic_train_output.csv
 - logistic_test_output.csv

Requires: train_cleaned.csv (and optionally test_cleaned.csv) in the same folder.
"""
import os
import numpy as np
import pandas as pd

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

class ManualLogistic:
    def __init__(self, lr=0.05, epochs=2500, verbose=True):
        self.lr = lr
        self.epochs = epochs
        self.verbose = verbose

    def fit(self, X, y):
        m, n = X.shape
        self.w = np.zeros((n,1))
        self.b = 0.0
        y = y.reshape(-1,1)
        for i in range(self.epochs):
            z = X.dot(self.w) + self.b
            yhat = sigmoid(z)
            cost = -(1/m) * np.sum(y * np.log(yhat+1e-12) + (1-y) * np.log(1-yhat+1e-12))
            dw = (1/m) * X.T.dot(yhat - y)
            db = (1/m) * np.sum(yhat - y)
            self.w -= self.lr * dw
            self.b -= self.lr * db
            if self.verbose and i % max(1, self.epochs//10) == 0:
                print(f"Epoch {i} cost={cost:.6f}")
        if self.verbose:
            print("Training finished.")
        return self

    def predict_proba(self, X):
        z = X.dot(self.w) + self.b
        return sigmoid(z).flatten()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

def safe_prepare(train_df, test_df):
    # Replace '3+' dependents
    if 'Dependents' in train_df.columns:
        train_df['Dependents'] = train_df['Dependents'].replace({'3+': 3, '3 +': 3})
    if test_df is not None and 'Dependents' in test_df.columns:
        test_df['Dependents'] = test_df['Dependents'].replace({'3+': 3, '3 +': 3})

    # simple mappings if still strings
    maps = [
        ('Gender', {'Male':1,'Female':0}),
        ('Married', {'Yes':1,'No':0}),
        ('Education', {'Graduate':1,'Not Graduate':0}),
        ('Self_Employed', {'Yes':1,'No':0}),
        ('Property_Area', {'Rural':0,'Semiurban':1,'Urban':2}),
    ]
    for col, mp in maps:
        if col in train_df.columns:
            train_df[col] = train_df[col].map(mp).where(train_df[col].isin(mp.keys()), train_df[col])
        if test_df is not None and col in test_df.columns:
            test_df[col] = test_df[col].map(mp).where(test_df[col].isin(mp.keys()), test_df[col])

    # coerce numeric columns with train medians
    feature_cols = [c for c in train_df.columns if c not in ('Loan_ID','Loan_Status')]
    medians = {}
    for c in feature_cols:
        s = pd.to_numeric(train_df[c], errors='coerce')
        med = s.median()
        if pd.isna(med):
            med = 0.0
        train_df[c] = s.fillna(med)
        medians[c] = med
        if test_df is not None and c in test_df.columns:
            test_df[c] = pd.to_numeric(test_df[c], errors='coerce').fillna(med)
    return train_df, test_df, feature_cols

def main():
    if not os.path.exists('train_cleaned.csv'):
        raise FileNotFoundError("train_cleaned.csv missing.")
    train = pd.read_csv('train_cleaned.csv')
    test = pd.read_csv('test_cleaned.csv') if os.path.exists('test_cleaned.csv') else None

    train_p, test_p, feature_cols = safe_prepare(train.copy(), test.copy() if test is not None else None)

    # Drop Loan_ID for training
    X_train_df = train_p[feature_cols].copy()
    y_train = train_p['Loan_Status'].astype(int).to_numpy()

    X_train = X_train_df.values.astype(float)

    # Normalize using train mean/std
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-10
    X_train_scaled = (X_train - mean) / std

    # Train
    model = ManualLogistic(lr=0.05, epochs=2500, verbose=True)
    model.fit(X_train_scaled, y_train)

    # Predict on train
    train_probs = model.predict_proba(X_train_scaled)
    train_preds = (train_probs >= 0.5).astype(int)

    # Save train output (preserve original columns)
    out_train = train.copy()
    out_train['Logistic_Prob'] = train_probs
    out_train['Logistic_Predicted'] = ['Y' if p==1 else 'N' for p in train_preds]
    out_train.to_csv('logistic_train_output.csv', index=False)
    print("Saved logistic_train_output.csv with Logistic_Prob and Logistic_Predicted")

    # Predict on test (if exists)
    if test_p is not None:
        X_test = test_p[feature_cols].values.astype(float)
        X_test_scaled = (X_test - mean) / std
        test_probs = model.predict_proba(X_test_scaled)
        test_preds = (test_probs >= 0.5).astype(int)
        out_test = test.copy()
        out_test['Logistic_Prob'] = test_probs
        out_test['Logistic_Predicted'] = ['Y' if p==1 else 'N' for p in test_preds]
        out_test.to_csv('logistic_test_output.csv', index=False)
        print("Saved logistic_test_output.csv with Logistic_Prob and Logistic_Predicted")
    else:
        print("No test_cleaned.csv found — skipped logistic test predictions.")

if __name__ == "__main__":
    main()
