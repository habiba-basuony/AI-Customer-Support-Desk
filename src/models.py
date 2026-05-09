import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report
from sentence_transformers import SentenceTransformer
import warnings
warnings.filterwarnings('ignore')

def train_classical_models(X_train, X_test, y_train, y_test):
    print("\n--- Training Classical ML Models ---")
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced', random_state=42),
        'SVM': SVC(kernel='linear', class_weight='balanced', random_state=42),
        'KNN': KNeighborsClassifier(),
        'Decision Tree': DecisionTreeClassifier(class_weight='balanced', random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        'AdaBoost': AdaBoostClassifier(random_state=42)
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results[name] = acc
        print(f"[+] {name} Accuracy: {acc * 100:.2f}%")
        
    best_model_name = max(results, key=results.get)
    print(f"\n[*] Best Classical Model: {best_model_name}")
    return models[best_model_name]

def run_bert_bonus(df, target_col='Ticket Type', text_col='Full_Text'):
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
    
    X_train, X_test, y_train, y_test = train_test_split(X_bert, y, test_size=0.2, random_state=42, stratify=y)
    
    print("Training SVM Classifier on BERT embeddings...")
    svm_clf = SVC(kernel='rbf', random_state=42)
    svm_clf.fit(X_train, y_train)
    y_pred = svm_clf.predict(X_test)
    
    print(f"\n[+] BERT + SVM Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("\nClassification Report (BERT + SVM):")
    print(classification_report(y_test, y_pred))