import pandas as pd
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

# Import custom modules
from src.eda import perform_eda
from src.preprocessing import clean_text
from src.models import train_classical_models, run_bert_bonus

def map_project_targets(row):
    """Map raw Kaggle ticket types to the 4 specific project categories"""
    ticket_type = str(row['Ticket Type']).lower()
    subject = str(row['Ticket Subject']).lower()
    
    if 'technical' in ticket_type:
        return 'Technical'
    elif 'billing' in ticket_type:
        return 'Billing'
    elif 'account' in subject: 
        return 'Account'
    else:
        return 'Other'

def main():
    print("========================================")
    print("   Customer Support Ticket Classifier   ")
    print("========================================\n")

    # 1. Load Data
    data_path = 'data/customer_support_tickets.csv'
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return

    print("[1] Loading Data and Mapping Targets...")
    df = pd.read_csv(data_path)
    df = df.drop_duplicates().copy()
    
    df['Ticket Subject'] = df['Ticket Subject'].fillna('')
    df['Ticket Description'] = df['Ticket Description'].fillna('')
    
    # Apply the project-specific target mapping (4 Classes)
    df['Target'] = df.apply(map_project_targets, axis=1)
    
    # Feature Weighting: Giving more weight to the subject
    df['Full_Text'] = (df['Ticket Subject'] + " ") * 3 + df['Ticket Description']

    # 2. Perform EDA
    print("\n[2] Executing Exploratory Data Analysis (EDA)...")
    perform_eda(df)

    # 3. Text Preprocessing
    print("\n[3] Preprocessing Text Data...")
    df['Clean_Text'] = df['Full_Text'].apply(clean_text)

    # 4. Feature Extraction
    print("\n[4] Extracting Features (TF-IDF)...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english', sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(df['Clean_Text']).toarray()
    y = df['Target'] # Using the newly mapped 4-class target

    # Splitting Data
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.2, random_state=42, stratify=y
    )

    # 5. Train Classical Models
    print("\n[5] Training Models...")
    best_model = train_classical_models(X_train, X_test, y_train, y_test)

    # 6. Run BERT Bonus Pipeline
    print("\n[6] Initializing Pretrained Embeddings (Bonus)...")
    run_bert_bonus(df, target_col='Target', text_col='Full_Text')

    print("\n========================================")
    print("        Pipeline Execution Complete     ")
    print("========================================")

if __name__ == "__main__":
    main()