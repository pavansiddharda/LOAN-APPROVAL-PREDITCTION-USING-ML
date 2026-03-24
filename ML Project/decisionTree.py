#!/usr/bin/env python3
"""
Decision Tree (entropy, categorical-aware) - updated to predict both train & test

Outputs:
 - trained_decision_tree.csv
 - test_decision_tree.csv (if test_cleaned.csv present)

Assumes train_cleaned.csv and optionally test_cleaned.csv are in current directory.
"""
import os
import math
import numpy as np
import pandas as pd
from collections import Counter

# ---------------- utilities ----------------
def entropy(y):
    if len(y) == 0:
        return 0.0
    counts = Counter(y)
    total = len(y)
    ent = 0.0
    for k in counts:
        p = counts[k] / total
        if p > 0:
            ent -= p * math.log2(p)
    return ent

def majority_class(y):
    if len(y) == 0:
        return 0
    return Counter(y).most_common(1)[0][0]

# ---------------- safe conversions ----------------
def safe_prepare_dfs(train_df, test_df):
    # map common categorical leftovers
    if 'Dependents' in train_df.columns:
        train_df['Dependents'] = train_df['Dependents'].replace({'3+': 3, '3 +': 3})
    if test_df is not None and 'Dependents' in test_df.columns:
        test_df['Dependents'] = test_df['Dependents'].replace({'3+': 3, '3 +': 3})

    # map simple categorical strings if they remain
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

    # coerce numeric columns by train medians
    # Build feature list (exclude Loan_ID and Loan_Status)
    cols = [c for c in train_df.columns if c not in ('Loan_ID','Loan_Status')]
    medians = {}
    for c in cols:
        series = pd.to_numeric(train_df[c], errors='coerce')
        med = series.median()
        if pd.isna(med):
            med = 0.0
        train_df[c] = series.fillna(med)
        medians[c] = med
        if test_df is not None and c in test_df.columns:
            test_series = pd.to_numeric(test_df[c], errors='coerce')
            test_df[c] = test_series.fillna(med)
    return train_df, test_df

# ---------------- decision tree implementation ----------------
class DTNode:
    def __init__(self, feature_index=None, threshold=None, is_categorical=False, category_value=None,
                 left=None, right=None, value=None):
        self.feature_index = feature_index
        self.threshold = threshold
        self.is_categorical = is_categorical
        self.category_value = category_value
        self.left = left
        self.right = right
        self.value = value

class DecisionTreeEntropy:
    def __init__(self, max_depth=6, min_samples_split=4):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def fit(self, X_df, y):
        X = X_df.values
        y_arr = np.array(y)
        self.feature_names = list(X_df.columns)
        self.root = self._build_tree(X, y_arr, depth=0)
        return self

    def _best_split(self, X, y):
        best_gain = 0.0
        best_idx = None
        best_thr = None
        best_is_cat = False
        best_cat_val = None
        base_entropy = entropy(y)
        n = len(y)
        n_features = X.shape[1]

        for idx in range(n_features):
            col_vals = X[:, idx]
            # detect numeric possibility
            is_numeric = True
            numeric_list = []
            for v in col_vals:
                try:
                    numeric_list.append(float(v))
                except:
                    is_numeric = False
                    break
            if is_numeric:
                uniq = np.unique(np.array(numeric_list))
                if len(uniq) <= 1:
                    continue
                thresholds = (uniq[:-1] + uniq[1:]) / 2.0
                for thr in thresholds:
                    left_mask = np.array([ (not np.isnan(v)) and (float(v) <= thr) for v in col_vals ])
                    right_mask = ~left_mask
                    y_l = y[left_mask]
                    y_r = y[right_mask]
                    if len(y_l) == 0 or len(y_r) == 0:
                        continue
                    p_l = len(y_l) / n
                    p_r = 1 - p_l
                    ent = p_l * entropy(y_l) + p_r * entropy(y_r)
                    gain = base_entropy - ent
                    if gain > best_gain:
                        best_gain = gain
                        best_idx = idx
                        best_thr = thr
                        best_is_cat = False
                        best_cat_val = None
            else:
                uniq = np.unique(col_vals.astype(object))
                if len(uniq) <= 1:
                    continue
                for cat in uniq:
                    left_mask = np.array([ v == cat for v in col_vals ])
                    right_mask = ~left_mask
                    y_l = y[left_mask]
                    y_r = y[right_mask]
                    if len(y_l) == 0 or len(y_r) == 0:
                        continue
                    p_l = len(y_l) / n
                    p_r = 1 - p_l
                    ent = p_l * entropy(y_l) + p_r * entropy(y_r)
                    gain = base_entropy - ent
                    if gain > best_gain:
                        best_gain = gain
                        best_idx = idx
                        best_thr = None
                        best_is_cat = True
                        best_cat_val = cat
        return best_idx, best_thr, best_gain, best_is_cat, best_cat_val

    def _build_tree(self, X, y, depth):
        # stopping criteria
        if depth >= self.max_depth or len(X) < self.min_samples_split or len(np.unique(y)) == 1:
            return DTNode(value=majority_class(y))
        idx, thr, gain, is_cat, cat_val = self._best_split(X, y)
        if idx is None or gain <= 0:
            return DTNode(value=majority_class(y))
        # create masks and split
        if is_cat:
            left_mask = np.array([ v == cat_val for v in X[:, idx] ])
        else:
            left_mask = np.array([ (not np.isnan(v)) and (float(v) <= thr) for v in X[:, idx] ])
        X_l, y_l = X[left_mask], y[left_mask]
        X_r, y_r = X[~left_mask], y[~left_mask]
        left_node = self._build_tree(X_l, y_l, depth + 1)
        right_node = self._build_tree(X_r, y_r, depth + 1)
        return DTNode(feature_index=idx, threshold=thr, is_categorical=is_cat, category_value=cat_val,
                      left=left_node, right=right_node)

    def _predict_row(self, node, row):
        if node.value is not None:
            return node.value
        if node.is_categorical:
            if row[node.feature_index] == node.category_value:
                return self._predict_row(node.left, row)
            else:
                return self._predict_row(node.right, row)
        else:
            try:
                val = float(row[node.feature_index])
            except:
                val = float('nan')
            if not np.isnan(val) and val <= node.threshold:
                return self._predict_row(node.left, row)
            else:
                return self._predict_row(node.right, row)

    def predict(self, X_df):
        X = X_df.values
        return np.array([self._predict_row(self.root, row) for row in X])

# ---------------- main ----------------
def main():
    # load
    train_path = "train_cleaned.csv"
    test_path = "test_cleaned.csv"
    if not os.path.exists(train_path):
        raise FileNotFoundError("train_cleaned.csv not found")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path) if os.path.exists(test_path) else None

    # preserve originals for outputs
    train_out = train_df.copy()
    test_out = test_df.copy() if test_df is not None else None

    # prepare (safe conversions + medians)
    train_df_prep, test_df_prep = safe_prepare_dfs(train_df.copy(), test_df.copy() if test_df is not None else None)

    # separate features
    if 'Loan_Status' not in train_df_prep.columns:
        raise KeyError("Loan_Status not found in train_cleaned.csv")
    feature_cols = [c for c in train_df_prep.columns if c != 'Loan_Status' and c != 'Loan_ID']
    X_train_df = train_df_prep[feature_cols].copy()
    y_train = train_df_prep['Loan_Status'].astype(int).to_numpy()

    # ensure test has same columns
    if test_df_prep is not None:
        for c in feature_cols:
            if c not in test_df_prep.columns:
                test_df_prep[c] = 0.0
        X_test_df = test_df_prep[feature_cols].copy()
    else:
        X_test_df = None

    # train tree
    dt = DecisionTreeEntropy(max_depth=6, min_samples_split=8)
    dt.fit(X_train_df, y_train)
    train_preds = dt.predict(X_train_df)
    acc = (train_preds == y_train).mean() * 100
    print(f"Decision Tree training accuracy: {acc:.2f}%")

    # save train output
    train_out['Loan_Status_Predicted'] = ['Y' if v==1 else 'N' for v in train_preds]
    train_out.to_csv("trained_decision_tree.csv", index=False)
    print("Saved trained_decision_tree.csv")

    # test predictions
    if X_test_df is not None:
        test_preds = dt.predict(X_test_df)
        test_out['Loan_Status_Predicted'] = ['Y' if v==1 else 'N' for v in test_preds]
        test_out.to_csv("test_decision_tree.csv", index=False)
        print("Saved test_decision_tree.csv")
    else:
        print("No test file found; skipped test predictions.")

if __name__ == "__main__":
    main()
