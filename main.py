import pandas as pd
import numpy as np
import os
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from src.eda import perform_eda
from src.preprocessing import clean_text
from src.models import train_classical_models, run_bert_bonus

OUTPUT_DIR = "plots"

def map_project_targets(row):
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

    data_path = 'data/customer_support_tickets.csv'
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}")
        return

    print("[1] Loading Data and Mapping Targets...")
    df = pd.read_csv(data_path)
    df = df.drop_duplicates().copy()
    df['Ticket Subject'] = df['Ticket Subject'].fillna('')
    df['Ticket Description'] = df['Ticket Description'].fillna('')
    df['Target'] = df.apply(map_project_targets, axis=1)
    df['Full_Text'] = (df['Ticket Subject'] + " ") * 3 + df['Ticket Description']

    print("\n[2] Executing Exploratory Data Analysis (EDA)...")
    perform_eda(df, output_dir=OUTPUT_DIR)

    print("\n[3] Preprocessing Text Data...")
    df['Clean_Text'] = df['Full_Text'].apply(clean_text)

    print("\n[4] Extracting Features (TF-IDF + Additional Features)...")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),
                            stop_words='english', sublinear_tf=True)
    X_tfidf = tfidf.fit_transform(df['Clean_Text']).toarray()

    # Additional hand-crafted features
    df['word_count']        = df['Full_Text'].apply(lambda x: len(str(x).split()))
    df['char_count']        = df['Full_Text'].apply(lambda x: len(str(x)))
    df['punct_count']       = df['Full_Text'].apply(
        lambda x: sum(1 for ch in str(x) if ch in string.punctuation)
    )
    extra_features = df[['word_count', 'char_count', 'punct_count']].values
    X_combined = np.hstack([X_tfidf, extra_features])
    print(f"[*] TF-IDF shape   : {X_tfidf.shape}")
    print(f"[*] Combined shape : {X_combined.shape}  (+3 hand-crafted features)")

    y = df['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y, test_size=0.2, random_state=42, stratify=y
    )

    print("\n[5] Training Classical Models...")
    best_model = train_classical_models(X_train, X_test, y_train, y_test,
                                        output_dir=OUTPUT_DIR)

    print("\n[6] Initializing Pretrained Embeddings (Bonus)...")
    run_bert_bonus(df, target_col='Target', text_col='Full_Text',
                   output_dir=OUTPUT_DIR)

    print("\n========================================")
    print("        Pipeline Execution Complete     ")
    print("========================================")

if __name__ == "__main__":
    main()