import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)

TRAIN_CANDIDATES = {
    'naive_bayes': ['trained_naive_bayes.csv', 'trained_naivebayes.csv', 'naive_bayes_train.csv', 'nb_train.csv'],
    'decision_tree': ['trained_decision_tree.csv', 'trained_decisiontree.csv', 'dt_train.csv'],
    'logistic': ['logistic_train_output.csv', 'trained_logistic.csv', 'logistic_train.csv'],
    'random_forest': ['comparison_with_rf.csv', 'trained_rf.csv', 'trained_random_forest.csv', 'comparison_with_rf.csv']
}

TEST_CANDIDATES = {
    'naive_bayes': ['test_naive_bayes.csv', 'nb_test.csv'],
    'decision_tree': ['test_decision_tree.csv', 'dt_test.csv'],
    'logistic': ['logistic_test_output.csv', 'logistic_test.csv'],
    'random_forest': ['comparison_test_with_rf.csv', 'test_with_rf.csv']
}

# common prediction column name candidates in order
PRED_COL_CANDIDATES = [
    'Loan_Status_Predicted', 'NB_Predicted', 'DT_Predicted',
    'Logistic_Predicted', 'RF_Predicted', 'Loan_Status', 'Prediction', 'pred', 'Predicted'
]

# -------------------------- Utility functions --------------------------

def find_file(patterns):
    """Return first matching file from list of patterns (exact or glob)."""
    for p in patterns:
        if os.path.exists(p):
            return p
    # try glob patterns if no exact match
    for p in patterns:
        matches = glob.glob(p)
        if matches:
            return matches[0]
    return None

def read_csv_try(path):
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        print(f"[WARN] Could not read {path}: {e}")
        return None

def detect_prediction_column(df):
    """Try to find a sensible prediction column name in df."""
    for c in PRED_COL_CANDIDATES:
        if c in df.columns:
            return c
    # heuristics: column with Y/N or 0/1 values
    for c in df.columns:
        sample = df[c].dropna().astype(str).map(lambda x: x.strip().upper()).unique()[:10]
        if len(sample) == 0:
            continue
        setvals = set(sample)
        if setvals.issubset({'Y','N','YES','NO','TRUE','FALSE','1','0','1.0','0.0','T','F'}):
            return c
    # if none found, return None
    return None

def normalize_pred_series(s):
    """Normalize a pandas Series of predictions to integers 0/1."""
    def conv(v):
        if pd.isna(v):
            return None
        sv = str(v).strip().upper()
        if sv in ('Y','YES','T','TRUE'):
            return 1
        if sv in ('N','NO','F','FALSE'):
            return 0
        try:
            fv = float(sv)
            return 1 if fv >= 0.5 else 0
        except:
            return None
    return s.map(conv)

def ensure_mergeable_index(df, prefer_key='Loan_ID'):
    """
    Return (df_indexed, keyname, was_positional)
    If prefer_key exists, set as index. Otherwise create a positional index column _row_index_.
    """
    if df is None:
        return None, None, False
    if prefer_key in df.columns:
        return df.set_index(prefer_key), prefer_key, False
    temp = df.copy()
    temp['_row_index_'] = np.arange(len(temp))
    return temp.set_index('_row_index_'), '_row_index_', True

def compute_metrics_safe(y_true, y_pred):
    """
    Robust metrics computation. y_true and y_pred can contain Y/N, 0/1, strings etc.
    Returns dict with accuracy, precision, recall, f1, support, confusion
    """
    def to_bin(arr):
        out = []
        for v in arr:
            if pd.isna(v):
                out.append(0)
                continue
            sv = str(v).strip().upper()
            if sv in ('1','1.0','Y','YES','TRUE','T'):
                out.append(1)
            elif sv in ('0','0.0','N','NO','FALSE','F'):
                out.append(0)
            else:
                try:
                    fv = float(sv)
                    out.append(1 if fv >= 0.5 else 0)
                except:
                    out.append(0)
        return np.array(out, dtype=int)

    y_true_arr = to_bin(y_true)
    y_pred_arr = to_bin(y_pred)
    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError(f"Length mismatch: y_true={len(y_true_arr)} vs y_pred={len(y_pred_arr)}")

    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
    support = int(np.sum(y_true_arr == 1))
    cm = confusion_matrix(y_true_arr, y_pred_arr)
    return {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'support': support, 'confusion': cm}

# -------------------------- Main flow --------------------------

def main():
    print("Starting comparison...")

    # find train/test cleaned files
    if not os.path.exists('train_cleaned.csv'):
        print("[ERROR] train_cleaned.csv not found in current directory. Aborting.")
        return
    train_clean = pd.read_csv('train_cleaned.csv')
    test_clean = pd.read_csv('test_cleaned.csv') if os.path.exists('test_cleaned.csv') else None

    # determine index strategy
    train_idxed, train_key, train_pos = ensure_mergeable_index(train_clean)
    if test_clean is not None:
        test_idxed, test_key, test_pos = ensure_mergeable_index(test_clean)
    else:
        test_idxed = test_key = None
        test_pos = False

    # discover model files
    found_train = {}
    found_test = {}
    for model, pats in TRAIN_CANDIDATES.items():
        f = find_file(pats)
        if f:
            found_train[model] = f
    for model, pats in TEST_CANDIDATES.items():
        f = find_file(pats)
        if f:
            found_test[model] = f

    print("Found train files:", found_train)
    print("Found test files:", found_test)

    train_preds = {}
    test_preds = {}

    # helper to align preds to train_clean index
    def align_predictions_to_index(df_model, pred_col, target_index, fallback_positional=True):
        """
        df_model: dataframe read from model file
        pred_col: column name in df_model with predictions
        target_index: index object of train_clean/test_clean
        returns normalized pandas Series aligned to target_index (0/1 ints)
        """
        # try join by Loan_ID if present
        if 'Loan_ID' in df_model.columns and ('Loan_ID' in target_index.names or 'Loan_ID' in target_index):
            try:
                df_set = df_model.set_index('Loan_ID')
                merged = pd.DataFrame(index=target_index).join(df_set[[pred_col]], how='left')
                s = normalize_and_fallback(merged[pred_col], df_model[pred_col], target_index, fallback_positional)
                return s
            except Exception:
                pass
        # if indices sizes equal, do positional
        if fallback_positional:
            s = normalize_and_fallback_on_position(df_model[pred_col], target_index)
            return s
        # last resort: attempt join by index types
        try:
            df_copy = df_model.copy()
            df_copy.index = target_index[:len(df_copy)]
            merged = pd.DataFrame(index=target_index).join(df_copy[[pred_col]], how='left')
            s = normalize_and_fallback(merged[pred_col], df_model[pred_col], target_index, fallback_positional)
            return s
        except Exception:
            # give series of None
            return pd.Series([None]*len(target_index), index=target_index)

    def normalize_and_fallback(series_merged, original_series, target_index, fallback_positional=True):
        """Normalize merged series; if many NaNs, fallback to positional mapping using original_series."""
        normalized = normalize_pred_series(series_merged)
        nan_count = normalized.isna().sum()
        if nan_count > 0 and fallback_positional:
            # fallback
            print("[WARN] Many missing after join; falling back to positional mapping.")
            return normalize_and_fallback_on_position(original_series.reset_index(drop=True), target_index)
        # fill remaining Nones with 0
        return normalized.fillna(0).astype(int).reindex(target_index)

    def normalize_and_fallback_on_position(series_pos, target_index):
        """Map positional series to target_index length (truncate/pad)."""
        arr = normalize_pred_series(series_pos.reset_index(drop=True))
        # if shorter, pad with zeros; if longer, truncate
        n_target = len(target_index)
        arr_list = arr.tolist()
        if len(arr_list) < n_target:
            arr_list = arr_list + [0]*(n_target - len(arr_list))
        else:
            arr_list = arr_list[:n_target]
        return pd.Series(arr_list, index=target_index).astype(int)

    # Process training model files
    for model, path in found_train.items():
        df = read_csv_try(path)
        if df is None:
            print(f"[WARN] Could not read training file for {model}: {path}")
            continue
        pred_col = detect_prediction_column(df)
        if pred_col is None:
            # try common fallback names
            possible = [c for c in df.columns if 'pred' in c.lower() or 'loan_status' in c.lower() or 'status' in c.lower()]
            pred_col = possible[0] if possible else None
        if pred_col is None:
            print(f"[WARN] Could not detect prediction column in {path}. Skipping this model.")
            continue
        print(f"[INFO] {model} train file: using column '{pred_col}' from {path}")
        series_aligned = align_predictions_to_index(df, pred_col, train_idxed.index, fallback_positional=True)
        train_preds[model] = series_aligned

    # Process test model files
    for model, path in found_test.items():
        df = read_csv_try(path)
        if df is None:
            print(f"[WARN] Could not read test file for {model}: {path}")
            continue
        pred_col = detect_prediction_column(df)
        if pred_col is None:
            possible = [c for c in df.columns if 'pred' in c.lower() or 'loan_status' in c.lower() or 'status' in c.lower()]
            pred_col = possible[0] if possible else None
        if pred_col is None:
            print(f"[WARN] Could not detect prediction column in {path}. Skipping test model.")
            continue
        print(f"[INFO] {model} test file: using column '{pred_col}' from {path}")
        if test_idxed is not None:
            series_aligned = align_predictions_to_index(df, pred_col, test_idxed.index, fallback_positional=True)
        else:
            # no test_clean with index — use positional mapping
            series_aligned = normalize_and_fallback_on_position(df[pred_col], pd.RangeIndex(len(df)))
        test_preds[model] = series_aligned

    # Build comparison_all_train
    comp_train = train_idxed.copy()
    for model, series in train_preds.items():
        comp_train[f'{model}_pred'] = series.values
    # Actual (binary)
    comp_train['Actual_bin'] = comp_train['Loan_Status'].map(lambda x: 1 if str(x).strip().upper() in ['Y','1','YES','TRUE'] else 0)
    comp_train_reset = comp_train.reset_index()
    comp_train_reset.to_csv('comparison_all_train.csv', index=False)
    print("[SAVED] comparison_all_train.csv")

    # Compute train metrics
    metrics_rows = []
    for model, series in train_preds.items():
        try:
            y_true = comp_train['Actual_bin'].to_numpy()
            y_pred = comp_train[f'{model}_pred'].to_numpy()
            m = compute_metrics_safe(y_true, y_pred)
            metrics_rows.append({
                'model': model,
                'accuracy': m['accuracy'],
                'precision': m['precision'],
                'recall': m['recall'],
                'f1': m['f1'],
                'support': m['support']
            })
        except Exception as e:
            print(f"[ERROR] computing metrics for {model} on train: {e}")
            metrics_rows.append({
                'model': model,
                'accuracy': None,
                'precision': None,
                'recall': None,
                'f1': None,
                'support': None
            })
    metrics_df_train = pd.DataFrame(metrics_rows).sort_values('accuracy', ascending=False, na_position='last')
    metrics_df_train.to_csv('metrics_summary_train.csv', index=False)
    print("[SAVED] metrics_summary_train.csv")
    print(metrics_df_train)

    # Accuracy bar chart - train
    if not metrics_df_train['accuracy'].isna().all():
        plt.figure(figsize=(7,4))
        names = metrics_df_train['model'].astype(str).tolist()
        accs = metrics_df_train['accuracy'].fillna(0).tolist()
        plt.bar(names, [a * 100 for a in accs])
        plt.ylabel('Accuracy (%)')
        plt.title('Model Accuracy on Training Set')
        plt.ylim(0, 100)
        plt.savefig('accuracy_bar_train.png', bbox_inches='tight')
        plt.close()
        print("[SAVED] accuracy_bar_train.png")

    # Confusion matrices - train
    for model in train_preds.keys():
        try:
            y_true = comp_train['Actual_bin'].to_numpy()
            y_pred = comp_train[f'{model}_pred'].to_numpy()
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(4,3))
            im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            ax.set_title(f'Confusion Matrix - {model} (train)')
            ax.set_xticks([0,1]); ax.set_yticks([0,1])
            ax.set_xticklabels(['Pred N','Pred Y']); ax.set_yticklabels(['Act N','Act Y'])
            for (i,j), val in np.ndenumerate(cm):
                ax.text(j, i, int(val), ha='center', va='center', color='white' if cm.max()>50 else 'black')
            fig.colorbar(im)
            plt.savefig(f'confusion_{model}_train.png', bbox_inches='tight')
            plt.close()
            print(f"[SAVED] confusion_{model}_train.png")
        except Exception as e:
            print(f"[WARN] Could not create confusion matrix for {model} on train: {e}")

    # Test outputs & metrics (if any)
    if len(test_preds) > 0:
        if test_idxed is not None:
            comp_test = test_idxed.copy()
        else:
            # create dataframe with positional index based on first test_preds length
            first_model = next(iter(test_preds))
            comp_test = pd.DataFrame(index=test_preds[first_model].index)

        for model, series in test_preds.items():
            comp_test[f'{model}_pred'] = series.values

        comp_test_reset = comp_test.reset_index()
        comp_test_reset.to_csv('comparison_all_test.csv', index=False)
        print("[SAVED] comparison_all_test.csv")

        # if test has labels, compute metrics
        test_has_labels = (test_idxed is not None and 'Loan_Status' in test_idxed.columns)
        if test_has_labels:
            metrics_rows_test = []
            actual_test_bin = test_idxed['Loan_Status'].map(lambda x: 1 if str(x).strip().upper() in ['Y','1','YES','TRUE'] else 0).to_numpy()
            for model, series in test_preds.items():
                try:
                    y_pred = series.to_numpy()
                    m = compute_metrics_safe(actual_test_bin, y_pred)
                    metrics_rows_test.append({
                        'model': model,
                        'accuracy': m['accuracy'],
                        'precision': m['precision'],
                        'recall': m['recall'],
                        'f1': m['f1'],
                        'support': m['support']
                    })
                except Exception as e:
                    print(f"[ERROR] computing metrics for {model} on test: {e}")
                    metrics_rows_test.append({
                        'model': model,
                        'accuracy': None,
                        'precision': None,
                        'recall': None,
                        'f1': None,
                        'support': None
                    })
            metrics_df_test = pd.DataFrame(metrics_rows_test).sort_values('accuracy', ascending=False, na_position='last')
            metrics_df_test.to_csv('metrics_summary_test.csv', index=False)
            print("[SAVED] metrics_summary_test.csv")
            print(metrics_df_test)

            # accuracy bar chart - test
            if not metrics_df_test['accuracy'].isna().all():
                plt.figure(figsize=(7,4))
                names = metrics_df_test['model'].astype(str).tolist()
                accs = metrics_df_test['accuracy'].fillna(0).tolist()
                plt.bar(names, [a * 100 for a in accs])
                plt.ylabel('Accuracy (%)')
                plt.title('Model Accuracy on Test Set')
                plt.ylim(0, 100)
                plt.savefig('accuracy_bar_test.png', bbox_inches='tight')
                plt.close()
                print("[SAVED] accuracy_bar_test.png")

            # confusion matrices - test
            for model in test_preds.keys():
                try:
                    y_true = actual_test_bin
                    y_pred = test_preds[model].to_numpy()
                    cm = confusion_matrix(y_true, y_pred)
                    fig, ax = plt.subplots(figsize=(4,3))
                    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
                    ax.set_title(f'Confusion Matrix - {model} (test)')
                    ax.set_xticks([0,1]); ax.set_yticks([0,1])
                    ax.set_xticklabels(['Pred N','Pred Y']); ax.set_yticklabels(['Act N','Act Y'])
                    for (i,j), val in np.ndenumerate(cm):
                        ax.text(j, i, int(val), ha='center', va='center', color='white' if cm.max()>50 else 'black')
                    fig.colorbar(im)
                    plt.savefig(f'confusion_{model}_test.png', bbox_inches='tight')
                    plt.close()
                    print(f"[SAVED] confusion_{model}_test.png")
                except Exception as e:
                    print(f"[WARN] Could not create confusion matrix for {model} on test: {e}")
        else:
            print("Test set exists but no ground-truth Loan_Status found — metrics on test not computed, only predictions saved.")
    else:
        print("No test model outputs found; skipped test comparison.")

    print("Comparison finished.")

if __name__ == "__main__":
    main()
