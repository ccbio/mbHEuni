import sys
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import recall_score, f1_score, roc_auc_score, balanced_accuracy_score

# ======================
# Core functional modules 
# ======================

def clr_transform(data):
    """(CLR)"""
    geometric_mean = np.exp(np.mean(np.log(data), axis=1, keepdims=True))
    return np.log(data / geometric_mean)

def merge_labels(df, gene_names):
    """merge multi gene-labels to one"""
    df['merged_label'] = 0
    for index, row in df.iterrows():
        if any(row[gene] == 1 for gene in gene_names):
            df.at[index, 'merged_label'] = 1
    return df

def load_and_process_data(mb_path, cluster_path, data_type="pathology", is_clr=True):
    """load input data and pre-processing"""
    # load clustering composition data
    cluster_df = pd.read_csv(cluster_path, index_col=0)
    cluster_df.set_index(cluster_df.columns[0], inplace=True)
    
    # load MB data based on data type
    if data_type == "pathology":
        mb_df = pd.read_excel(mb_path, engine='openpyxl')
        mb_df = mb_df.rename(columns={"sample": "Samples"})
        mb_df["group"] = mb_df["group"].str.replace("G3", "G4")
        mb_df.index = mb_df["Samples"]
        mb_df = mb_df.drop(columns=["Samples"])
    else:  # mutation
        mb_df = pd.read_excel(mb_path, engine='openpyxl')
        mb_df = mb_df.rename(columns={"pathology ID": "Samples"})
        mb_df.index = mb_df["Samples"]
        mb_df = mb_df.drop(["Name", "Samples"], axis=1)
        mb_df = mb_df.map(lambda x: 1 if pd.notna(x) else 0)
    
    # apply CLR transfer
    if is_clr:
        cluster_df = cluster_df + 0.1
        cluster_data = pd.DataFrame(
            data=clr_transform(cluster_df.values),
            columns=cluster_df.columns,
            index=cluster_df.index
        )
    else:
        cluster_data = cluster_df.copy()
    
    # merger datasets
    merged_df = mb_df.merge(cluster_data, left_index=True, right_index=True, how='left')
    merged_df = merged_df.dropna()
    merged_df.index = [f'x{idx}' for idx in merged_df.index]
    
    # split features and labels
    split_idx = len(mb_df.columns)
    return merged_df.iloc[:, split_idx:], merged_df.iloc[:, :split_idx]

def train_lasso_model(X_train, y_train, cores=-1):
    """apply grid-search training Lasso"""
    pipeline = Pipeline([
        #('scaler', StandardScaler()),
        ('lasso', LogisticRegression(
            penalty='l1', 
            solver='liblinear', 
            max_iter=100000,
            class_weight='balanced'
        ))
    ])
    
    param_grid = {'lasso__C': np.logspace(-4, 4, 50)}
    
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='roc_auc',
        cv=StratifiedKFold(n_splits=5),
        n_jobs=cores,
        verbose=1
    )
    grid_search.fit(X_train, y_train)
    return grid_search.best_estimator_

def run_cross_validation(X, y, repeats=1, folds=2, cores=-1):
    """Apply K-fold CV"""
    np.random.seed(1234)
    results = []
    feature_importances = []
    prob_predictions = []
    
    skf = StratifiedKFold(n_splits=folds, shuffle=True)
    
    for repeat in range(repeats):
        fold_results = []
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            
            model = train_lasso_model(X_train, y_train, cores)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            # record importance of feature 
            coefs = model.named_steps['lasso'].coef_[0]
            feature_importances.append(dict(zip(X.columns, coefs)))
            
            # save predicting results 
            prob_predictions.append(pd.DataFrame({
                'repeat': repeat,
                'fold': fold,
                'true_label': y_test,
                'pred_prob': y_proba
            }))
            
            # predictions
            metrics = {
                'recall': recall_score(y_test, y_pred, pos_label=1),
                'f1': f1_score(y_test, y_pred, pos_label=1),
                'roc_auc': roc_auc_score(y_test, y_proba),
                'balanced_acc': balanced_accuracy_score(y_test, y_pred)
            }
            fold_results.append(metrics)
        
        results.append(fold_results)
    
    return results, feature_importances, pd.concat(prob_predictions)

def analyze_feature_importance(importances):
    """importance of molecular features"""
    importance_df = pd.DataFrame(importances)
    summary = importance_df.abs().mean().sort_values(ascending=False)
    return summary[summary > 0]

def save_results(results, importances, predictions, output_dir, prefix):
    """save all results """
    # create output path
    os.makedirs(output_dir, exist_ok=True)
    
    # save evaluation index 
    flat_results = []
    for repeat, fold_results in enumerate(results):
        for fold, metrics in enumerate(fold_results):
            flat_results.append({
                'repeat': repeat,
                'fold': fold,
                **metrics
            })
    pd.DataFrame(flat_results).to_csv(f"{output_dir}/{prefix}_metrics.csv", index=False)
    
    # save features 
    feature_summary = analyze_feature_importance(importances)
    feature_summary.to_csv(f"{output_dir}/{prefix}_feature_importance.csv")
    
    # 
    predictions.to_csv(f"{output_dir}/{prefix}_predictions.csv", index=False)

# ======================
# main program 
# ======================

def main():
    # 
    CONFIG = {
        "output_dir": "C:/Users/17741/Desktop/MB项目代码/results",
        "pathology_data": {
            "mb_path": "C:/Users/17741/Desktop/MB项目代码/group.xlsx",
            "cluster_path": "C:/Users/17741/Desktop/MB项目代码/uni_leiden_bili.csv",
            "labels": ["G4", "SHH", "WNT"]
        },
        "mutation_data": {
            "mb_path": "C:/Users/17741/Desktop/MB项目代码/MB_基因点突变缺失插入22(1).xlsx",
            "cluster_path": "C:/Users/17741/Desktop/MB项目代码/uni_leiden_bili.csv",
            "labels": ["CTNNB1", "PTCH1", "TP53", "merged_label"]
        }
    }
    
    # pathology analysis 
    print("Processing pathology data...")
    X_path, Y_path = load_and_process_data(
        CONFIG["pathology_data"]["mb_path"],
        CONFIG["pathology_data"]["cluster_path"]
    )
    Y_path = pd.get_dummies(Y_path['group']).astype(int)
    print(X_path.head())
    print(Y_path.head)
    
    for label in CONFIG["pathology_data"]["labels"]:
        print(f"Analyzing {label} subtype...")
        results, importances, preds = run_cross_validation(
            X_path, Y_path[label]
        )
        save_results(
            results, importances, preds,
            CONFIG["output_dir"],
            f"pathology_{label}"
        )
    # mutation analysis  
    print("\nProcessing mutation data...")
    X_mut, Y_mut = load_and_process_data(
        CONFIG["mutation_data"]["mb_path"],
        CONFIG["mutation_data"]["cluster_path"],
        data_type="mutation"
    )
    Y_mut = merge_labels(Y_mut, CONFIG["mutation_data"]["labels"][:-1])
    print(X_mut.head())
    print(Y_mut.head)

    for label in CONFIG["mutation_data"]["labels"]:
        print(f"Analyzing {label} mutations...")
        results, importances, preds = run_cross_validation(
            X_mut, Y_mut[label]
        )
        save_results(
            results, importances, preds,
            CONFIG["output_dir"],
            f"mutation_{label}"
        )

if __name__ == "__main__":
    start_time = time.time()
    main()
    print(f"Total execution time: {time.time()-start_time:.2f} seconds")