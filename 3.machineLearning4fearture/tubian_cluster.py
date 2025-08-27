#load base packages
import sys
import os
import time
import numpy as np
import pandas as pd
# machine learning related packages 
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split #用于数据分割
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from sklearn.metrics import accuracy_score, recall_score,f1_score, roc_curve,auc,make_scorer,balanced_accuracy_score,roc_auc_score,balanced_accuracy_score#
from sklearn.feature_selection import SelectFdr

#plot related packages
import matplotlib.pyplot as plt
import seaborn as sns



def clr_transform(data):
    """
    CLr
    data
    return:CLr results 
    """
     # 
    geometric_mean = np.exp(np.mean(np.log(data), axis=1, keepdims=True))
    # apply CLR transfer
    clr_data = np.log(data / geometric_mean)
    return clr_data



def data_progress(MB_data,cluster_percentage,is_CLr=True):
    """
    step1:data pre-processing 
    MB_data: raw MB data with csv format
    cluster_percentage: clustering results with xlsx format
    is_CLr: to do clr or not
    """
    data_df = pd.read_csv(cluster_percentage,index_col=0)
    data_df.set_index(data_df.columns[0], inplace=True)
    data_tu = pd.read_excel(MB_data,engine='openpyxl')
    data_tu = data_tu.rename(columns={"pathID": "Samples"})
    data_tu.index = data_tu["Samples"]
    data_tu = data_tu.drop(["Name","Samples"],axis = 1)
    data_tu = data_tu.map(lambda x: 1 if pd.notna(x) else x)
    data_tu = data_tu.fillna(0)
    len_tu = len(data_tu.columns.tolist())
    if is_CLr:
        data_1 = data_df.copy()
        data_1  = data_1+0.1
        data_clr = clr_transform(data_1.to_numpy())
        data_clr = pd.DataFrame(data = data_clr,columns=data_df.columns.tolist(),index=data_df.index.tolist())
        result2 = data_tu.merge(data_clr, left_index=True, right_index=True, how='left')
        result2 = result2.dropna()
        result2.index = ['x' + str(idx) for idx in result2.index]
        return result2.iloc[:,len_tu:],result2.iloc[:,:len_tu]
    else:
        result1 = data_tu.merge(data_df, left_index=True, right_index=True, how='left')
        result1 = result1.dropna()
        result1.index = ['x' + str(idx) for idx in result1.index]
        return result1.iloc[:,len_tu:],result1.iloc[:,:len_tu]



def feature_selection(X_train, y_train,method="univariate"):
    """
    feature selection function
    X_train:training data 
    y_train: training labels
    """

    #single factor feature selection
    if method == "univariate":
        selector = SelectFdr(alpha=0.05)  
        selector.fit(X_train, y_train)
        # 
        selected_features = X_train.columns[selector.get_support()]
    return selected_features



def fit_lasso_model(X_train, y_train, cores=-1):
    """
    X_train:
    y_train:
    cores:number of CPUs, and -1 mean use all cores
    """
    # 
    param_grid = {
        'lasso__C': np.logspace(-4, 4, 100)  
    }
    # set to GridSearchCV for seaching optimal parameters 

    # create Pipeline
    pipeline = Pipeline([
        #('scaler', MinMaxScaler()),
        ('lasso',  LogisticRegression(penalty='l1', solver='liblinear', max_iter=10000, class_weight='balanced'))
    ])
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring='roc_auc',
        cv=StratifiedKFold(n_splits=5),
        n_jobs=cores,
        error_score=np.nan
    )
    grid_search.fit(X_train, y_train)
    #   
    grid_search.fit(X_train, y_train)
    best = grid_search.best_estimator_
    return best


# def fit_random_forest_model(X_train, y_train, cores=-1):
#     rf = RandomForestClassifier(class_weight='balanced', n_jobs=cores)
#     param_grid = {
#         'n_estimators': [50, 100, 200,300,500,800,1000],
#         'max_depth': [3, 5, 10, None],
#         'min_samples_split': [2, 5, 10],
#         'min_samples_leaf': [1, 2, 4]
#     }
#     grid_search = GridSearchCV(
#         estimator=rf,
#         param_grid=param_grid,
#         scoring='roc_auc',
#         cv=StratifiedKFold(n_splits=5),
#         n_jobs=cores,
#         error_score=np.nan
#     )
#     grid_search.fit(X_train, y_train)
#     grid_search.fit(X_train, y_train)
#     best = grid_search.best_estimator_
#     return best

# def fit_svm_model(X_train, y_train, cores=-1):
#     """
#     Fits an SVM model for binary classification.
#     X_train: Training feature data
#     y_train: Training label data
#     cores: Number of cores to use, -1 means use all available cores
#     return: Best fitted SVM model
#     """
#     param_grid = {
#         'svm__C': np.logspace(-4, 4, 50),
#         'svm__kernel': ['linear', 'rbf'],
#         'svm__gamma': np.logspace(-4, 1, 50)
#     }
#     pipeline = Pipeline([
#         #('scaler', MinMaxScaler()),
#         ('svm', SVC(probability=True, class_weight='balanced', max_iter=100000))
#     ])
#     grid_search = GridSearchCV(
#         estimator=pipeline,
#         param_grid=param_grid,
#         scoring='roc_auc',
#         cv=StratifiedKFold(n_splits=5),
#         n_jobs=cores,
#         error_score=np.nan
#     )
#     grid_search.fit(X_train, y_train)
#     best = grid_search.best_estimator_
#     return best


# def fit_naive_bayes_model(X_train, y_train):
#     nb = GaussianNB()
#     nb.fit(X_train, y_train)
#     return nb





def Cv_process(X,y,repeats = 10,flods=10,cores=-1,method="lasso"):
    """
    step2: 10 times 10-fold CVs via Lasso trainning 
    X: feature data 
    y: sample labels
    """
    print("---------------staring CV-----------------------")
    np.random.seed(1234)#
    repeats_evaluation_list = []
    predict_prob_repeats = []
    for r in range(repeats):
        print(f"Starting repeat {r + 1}/{repeats} with method {method}")
        flods_list = []
        predict_prob_list = []
        indices = y.index
        # 
        skf = StratifiedKFold(n_splits=flods, shuffle=True)
        # 
        index_list = []#
        for train_idx, test_idx in skf.split(indices, y):
            train_indices = indices[train_idx]
            test_indices = indices[test_idx]
            # 
            index_list.append({"train": train_indices, "test": test_indices})

        for i in index_list:
            #
            feature_importance = []
            # 
            X_train, X_test = X.loc[i["train"]], X.loc[i["test"]]
            y_train, y_test = y.loc[i["train"]], y.loc[i["test"]]

            if method == "lasso":
                model = fit_lasso_model(X_train, y_train, cores)
                # 
                feature_names = X_train.columns
                importance_with_names = dict(zip(feature_names.tolist(), model.named_steps['lasso'].coef_[0]))
                feature_importance.append(importance_with_names)

            y_pred = model.predict(X_test)
            weight_recall_1 = recall_score(y_test, y_pred, average=None)[1]
            weight_f1_1 = f1_score(y_test, y_pred, average=None)[1]
            roc_auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
            weights_accuracy = balanced_accuracy_score(y_test, y_pred)
            flods_list.append({"recall_1": weight_recall_1, "f1_1": weight_f1_1, "roc_auc": roc_auc, "weights_accuracy": weights_accuracy, "feature_importance": feature_importance})
            
            # 
            predict_prob_list.append({"predict_prob": model.predict_proba(X_test)[:, 1], "y_test": y_test,"y_pred": y_pred})
            
        # 
        repeats_evaluation_list.append(flods_list)
        predict_prob_repeats.append(predict_prob_list)
    return repeats_evaluation_list,predict_prob_repeats


def data_analysis(repeats, pdf_path,method_list = None):
    """
    step3:anlysis results of 10 step2 
    print("--------------------------------------")
    colors = {method: plt.cm.tab10(i / len(method_list)) for i, method in enumerate(method_list)}  # 

    # 
    metrics = ["recall_1", "f1_1", "roc_auc", "weights_accuracy"]
    fig, axes = plt.subplots(2, 2, figsize=(20, 10))
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        method_data = {}
        for method, repeats_list in repeats.items():
            method_data[method] = []
            for i in repeats_list:
                for j in i:
                    method_data[method].append(j[metric])

        sns.boxplot(data=list(method_data.values()), ax=axes[idx], palette=[colors[method] for method in method_data.keys()])
        axes[idx].set_title(metric, fontsize=16)
        axes[idx].set_xticklabels(method_data.keys(), fontsize=12)
        axes[idx].set_xlabel("Method", fontsize=14)
        axes[idx].set_ylabel(metric, fontsize=14)

    handles = [plt.Line2D([0], [0], color=color, lw=4) for color in colors.values()]
    labels = colors.keys()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=len(labels), fontsize=14)
    plt.tight_layout()
    plt.savefig(pdf_path.replace(".pdf", "_overall.pdf"), dpi=600)
    plt.show()

    # 
    for idx, metric in enumerate(metrics):
        repeat_metrics_data = {method: [] for method in repeats.keys()}
        for method, repeats_list in repeats.items():
            for repeat_idx, folds_list in enumerate(repeats_list):
                fold_metrics = []
                for fold in folds_list:
                    fold_metrics.append(fold[metric])
                repeat_metrics_data[method].append(fold_metrics)

        plt.figure(figsize=(20, 10))
        for method_idx, (method, data) in enumerate(repeat_metrics_data.items()):
            positions = np.arange(len(data)) + method_idx * 0.3
            sns.boxplot(data=data, color=colors[method], width=0.25, positions=positions)

        plt.title(f"{metric} - All Repeats", fontsize=16)
        plt.xlabel("Repeat", fontsize=14)
        plt.ylabel(metric, fontsize=14)
        plt.xticks(np.arange(len(data)) + 0.15, [f"Repeat {i+1}" for i in range(len(data))], fontsize=12)

        handles = [plt.Line2D([0], [0], color=color, lw=4) for color in colors.values()]
        labels = colors.keys()
        plt.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=len(labels), fontsize=14)

        plt.tight_layout()
        plt.savefig(pdf_path.replace(".pdf", f"_{metric}_detailed.pdf"), dpi=600)
        plt.show()


def merge_labels(df, gene_names):
    #
    df['merged_label'] = 0
    
    # 
    for index, row in df.iterrows():
        for gene in gene_names:
            if row[gene] == 1:
                df.at[index, 'merged_label'] = 1
                break  # 
    
    return df




if __name__ == "__main__":
    MB_data = "/data_group/cunyupeng/fanjinhua/Yuyue_Home/py_project/JH-project/lasso_fx/MB_mut.xlsx"
    cluster_percentage = "/data_group/cunyupeng/fanjinhua/Yuyue_Home/py_project/JH-project/lasso_fx/uni_leiden_bili.csv"
    """
    # 
    mb_df = pd.read_excel(MB_data, engine='openpyxl')
    missing_ratio = mb_df.isna().mean().sort_values()
    print("")
    print(missing_ratio)
    """
    #for gene_name in ["CTNNB1","PTCH1","TP53"]:#,"DDX3X","SMARCA4"
    #
    X, Y = data_progress(MB_data, cluster_percentage, is_CLr=True)
    gene_names = ["CTNNB1", "PTCH1", "TP53"]
    Y = merge_labels(Y, gene_names)
    print(Y["merged_label"].value_counts())
    gene_name = "merged_label"  # 
    print(f"Processing gene: {gene_name}")
    csv_path = f"/data_group/cunyupeng/fanjinhua/Yuyue_Home/py_project/JH-project/lasso_fx/leidun_{gene_name}_.csv"  
    repeats_evalution = {}
    repeats_predict = {}
    #
    method_list = ["lasso"]#, "naive_bayes","random_forest"
    for method in method_list:
        print(f"Starting method: {method}")
        start_time = time.time()
        repeats_evalution[method],repeats_predict[method]= Cv_process(X, Y[gene_name], repeats=10, flods=10, cores=-1, method=method)
        elapsed_time = time.time() - start_time
        print(f"Finished method: {method} in {elapsed_time:.2f} seconds")
        # Save each metric from repeats into separate CSV files
        for metric in ["recall_1", "f1_1", "roc_auc", "weights_accuracy"]:
            metric_data = []
            for method, repeats_list in repeats_evalution.items():
                for repeat_idx, folds_list in enumerate(repeats_list):
                    for fold_idx, fold in enumerate(folds_list):
                        metric_data.append({
                            "Method": method,
                            "Repeat": repeat_idx + 1,
                            "Fold": fold_idx + 1,
                            metric: fold[metric]
                        })
            # Convert to DataFrame
            metric_df = pd.DataFrame(metric_data)
            #print(metric_df.head())
            # Save to CSV
            metric_df.to_csv(csv_path.replace(".csv", f"{method}_{metric}.csv"), index=False)


        #
        predict_prob_list = []
        for method, predict_list in repeats_predict.items():
            for repeat_idx, folds_list in enumerate(predict_list):
                for fold_idx, fold in enumerate(folds_list):
                    for i in range(len(fold["predict_prob"])):
                        predict_prob_list.append({
                            "Method": method,
                            "Repeat": repeat_idx + 1,
                            "Fold": fold_idx + 1,
                            "Predict_Prob": fold["predict_prob"][i],
                            "True_Value": fold["y_test"].values[i]
                        })
        # 
        predict_prob_df = pd.DataFrame(predict_prob_list)
        predict_prob_df.to_csv(csv_path.replace(".csv", f"{method}_predict_prob.csv"), index=False) 

        #
        all_importance = []
        for method in method_list:
            for i in repeats_evalution[method]:
                for j in i:
                    all_importance.extend(j["feature_importance"])
        # convert importance values to dataframe
        importance_df = pd.DataFrame(all_importance)
        #
        importance_median = importance_df.median(axis=0)
            # 
        importance_median = importance_median[importance_median != 0].sort_values(ascending=False)
        """
        # 
        plt.figure(figsize=(10, 8))
        ax = importance_median.plot(kind='barh', color='skyblue')
        plt.xlabel('Importance', fontsize=14)
        plt.ylabel('Features', fontsize=14)
        plt.title('Feature Importance (Median)', fontsize=16)
        plt.gca().invert_yaxis()  # 

        # 
        for i, v in enumerate(importance_median):
            ax.text(v, i, f"{v:.2f}", va='center', fontsize=10, color='black')

        plt.tight_layout()
        plt.savefig(pdf_path.replace(".pdf", "_importance_barh.pdf"), dpi=600)
        plt.show()
        #
        """
        importance_median.to_csv(csv_path.replace(".csv", f"{method}_importance.csv"), index=True, header=True)