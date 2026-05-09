import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.preprocessing import label_binarize
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')


def plot_confusion_matrix(y_test, y_pred, model_name, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    labels = sorted(set(y_test))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    safe_name = model_name.lower().replace(' ', '_')
    plt.savefig(f"{output_dir}/confusion_matrix_{safe_name}.png")
    plt.close()
    print(f"[*] Confusion matrix saved for {model_name}")


def compute_roc_auc(y_test, y_score, classes):
    y_bin = label_binarize(y_test, classes=classes)
    if y_bin.shape[1] == 1:
        return None
    try:
        score = roc_auc_score(y_bin, y_score, multi_class='ovr', average='macro')
        return score
    except Exception:
        return None


def plot_model_comparison(results, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    df_results = pd.DataFrame(results).T
    df_results = df_results.sort_values('Accuracy', ascending=False)

    print("\n--- Model Comparison Table ---")
    print(df_results.to_string())

    plt.figure(figsize=(10, 6))
    colors = ['#2196F3' if i == 0 else '#90CAF9' for i in range(len(df_results))]
    bars = plt.barh(df_results.index, df_results['Accuracy'] * 100, color=colors)
    plt.xlabel('Accuracy (%)')
    plt.title('Model Comparison - Accuracy')
    plt.xlim(0, 100)
    for bar, val in zip(bars, df_results['Accuracy'] * 100):
        plt.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                 f'{val:.2f}%', va='center', fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/model_comparison.png")
    plt.close()
    print("[*] Model comparison chart saved.")
    return df_results


def train_classical_models(X_train, X_test, y_train, y_test, output_dir="plots"):
    print("\n--- Training Classical ML Models ---")

    classes = sorted(y_train.unique())

    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced',
                                                   random_state=42),
        'SVM': SVC(kernel='linear', class_weight='balanced', random_state=42,
                   probability=True),
        'KNN': KNeighborsClassifier(),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42,
                                                n_jobs=-1),
        'AdaBoost': AdaBoostClassifier(random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        cv_scores = cross_val_score(model, X_train, y_train, cv=cv,
                                    scoring='accuracy', n_jobs=-1)

        roc_auc = None
        if hasattr(model, 'predict_proba'):
            y_score = model.predict_proba(X_test)
            roc_auc = compute_roc_auc(y_test, y_score, classes)

        results[name] = {
            'Accuracy': acc,
            'CV Mean': cv_scores.mean(),
            'CV Std': cv_scores.std(),
            'ROC-AUC': roc_auc if roc_auc is not None else 'N/A'
        }

        print(f"\n[+] {name}")
        print(f"    Accuracy      : {acc * 100:.2f}%")
        print(f"    CV (5-fold)   : {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")
        if roc_auc:
            print(f"    ROC-AUC (OvR) : {roc_auc:.4f}")
        print(classification_report(y_test, y_pred, zero_division=0))

        plot_confusion_matrix(y_test, y_pred, name, output_dir)

    best_model_name = max(results, key=lambda k: results[k]['Accuracy'])
    print(f"\n[*] Best Classical Model: {best_model_name} "
          f"({results[best_model_name]['Accuracy'] * 100:.2f}%)")

    plot_model_comparison(results, output_dir)

    # Hyperparameter tuning on the best model
    print(f"\n--- Hyperparameter Tuning (RandomizedSearchCV) on: {best_model_name} ---")
    best_base = models[best_model_name]

    param_grids = {
        'Logistic Regression': {
            'C': [0.01, 0.1, 1, 10, 100],
            'solver': ['lbfgs', 'saga'],
            'max_iter': [1000, 2000]
        },
        'SVM': {
            'C': [0.1, 1, 10],
            'kernel': ['linear', 'rbf'],
        },
        'Random Forest': {
            'n_estimators': [100, 200, 300],
            'max_depth': [None, 10, 20],
            'min_samples_split': [2, 5]
        },
        'Decision Tree': {
            'max_depth': [None, 5, 10, 20],
            'min_samples_split': [2, 5, 10]
        },
        'KNN': {
            'n_neighbors': [3, 5, 7, 11],
            'weights': ['uniform', 'distance']
        },
        'AdaBoost': {
            'n_estimators': [50, 100, 200],
            'learning_rate': [0.5, 1.0, 1.5]
        }
    }

    param_grid = param_grids.get(best_model_name, {})
    if param_grid:
        search = RandomizedSearchCV(
            best_base, param_grid,
            n_iter=10, cv=5, scoring='accuracy',
            random_state=42, n_jobs=-1, verbose=1
        )
        search.fit(X_train, y_train)
        tuned_pred = search.best_estimator_.predict(X_test)
        tuned_acc  = accuracy_score(y_test, tuned_pred)
        print(f"[*] Best params  : {search.best_params_}")
        print(f"[*] Tuned accuracy: {tuned_acc * 100:.2f}%  "
              f"(base: {results[best_model_name]['Accuracy'] * 100:.2f}%)")
        print(classification_report(y_test, tuned_pred, zero_division=0))
        plot_confusion_matrix(y_test, tuned_pred, f"{best_model_name}_tuned", output_dir)
        return search.best_estimator_

    return models[best_model_name]


def run_bert_bonus(df, target_col='Ticket Type', text_col='Full_Text', output_dir="plots"):
    print("\n--- Executing BERT Bonus Pipeline ---")
    print("Loading SentenceTransformer model (all-mpnet-base-v2)...")

    try:
        bert_model = SentenceTransformer('all-mpnet-base-v2')
    except Exception as e:
        print(f"Error loading BERT model: {e}")
        return

    print("Encoding text to 768-dim vectors. This may take a moment...")
    X_bert = bert_model.encode(df[text_col].tolist(), show_progress_bar=True)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X_bert, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training SVM Classifier on BERT embeddings...")
    svm_clf = SVC(kernel='rbf', random_state=42, probability=True)
    svm_clf.fit(X_train, y_train)
    y_pred = svm_clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"\n[+] BERT + SVM Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report (BERT + SVM):")
    print(classification_report(y_test, y_pred, zero_division=0))

    plot_confusion_matrix(y_test, y_pred, "BERT_SVM", output_dir)

    classes = sorted(y_train.unique())
    y_score = svm_clf.predict_proba(X_test)
    roc_auc = compute_roc_auc(y_test, y_score, classes)
    if roc_auc:
        print(f"[+] BERT + SVM ROC-AUC (OvR): {roc_auc:.4f}")