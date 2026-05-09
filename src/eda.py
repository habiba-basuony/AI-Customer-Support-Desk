import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.feature_extraction.text import CountVectorizer
import os


def perform_eda(df, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    print("--- Starting Exploratory Data Analysis (EDA) ---")

    # ------------------------------------------------------------------
    # 1. Data Understanding
    # ------------------------------------------------------------------
    print("[*] Data Shape:", df.shape)
    print("[*] Data Types:\n", df.dtypes)
    missing = df.isnull().sum()
    print("[*] Missing Values:\n", missing[missing > 0] if missing.sum() > 0 else "None")
    print("[*] Duplicates:", df.duplicated().sum())
    print("[*] Basic Statistics:\n", df.describe(include='all'))

    # ------------------------------------------------------------------
    # 2. Target / Label Analysis
    # ------------------------------------------------------------------
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Ticket Type', palette='viridis')
    plt.title('Target Distribution (Class Imbalance Check)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/target_distribution.png")
    plt.close()

    # ------------------------------------------------------------------
    # 3. Numerical Feature Analysis
    # ------------------------------------------------------------------
    if 'Customer Age' in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(df['Customer Age'], kde=True, ax=axes[0], color='blue', bins=30)
        axes[0].set_title('Age Distribution (Histogram)')
        sns.boxplot(x=df['Customer Age'], ax=axes[1], color='orange')
        axes[1].set_title('Age Outliers Check (Boxplot)')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/numerical_analysis_age.png")
        plt.close()

    # ------------------------------------------------------------------
    # 4. Categorical Feature Analysis
    # ------------------------------------------------------------------
    if 'Product Purchased' in df.columns:
        plt.figure(figsize=(12, 6))
        top_products = df['Product Purchased'].value_counts().nlargest(10)
        sns.barplot(x=top_products.values, y=top_products.index, palette='magma')
        plt.title('Top 10 Products Purchased')
        plt.xlabel('Count')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/categorical_analysis_products.png")
        plt.close()

    # Category vs Target relationship
    if 'Product Purchased' in df.columns and 'Ticket Type' in df.columns:
        top5_products = df['Product Purchased'].value_counts().nlargest(5).index
        df_top = df[df['Product Purchased'].isin(top5_products)]
        plt.figure(figsize=(14, 6))
        ct = pd.crosstab(df_top['Product Purchased'], df_top['Ticket Type'])
        ct.plot(kind='bar', figsize=(14, 6), colormap='tab10')
        plt.title('Top 5 Products vs Ticket Type (Category vs Target)')
        plt.xlabel('Product Purchased')
        plt.ylabel('Count')
        plt.xticks(rotation=30)
        plt.legend(title='Ticket Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/category_vs_target.png")
        plt.close()

    # ------------------------------------------------------------------
    # 5. Correlation Matrix Heatmap (numerical columns)
    # ------------------------------------------------------------------
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(num_cols) > 1:
        plt.figure(figsize=(10, 8))
        corr = df[num_cols].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                    mask=mask, vmin=-1, vmax=1, linewidths=0.5)
        plt.title('Correlation Matrix Heatmap')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/correlation_heatmap.png")
        plt.close()

    # ------------------------------------------------------------------
    # 6. Text Data Analysis
    # ------------------------------------------------------------------
    text_col = 'Full_Text' if 'Full_Text' in df.columns else 'Ticket Description'

    if text_col in df.columns:
        # Token length distribution
        df['token_length'] = df[text_col].apply(lambda x: len(str(x).split()))
        df['char_length'] = df[text_col].apply(lambda x: len(str(x)))

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(df['token_length'], bins=40, kde=True, ax=axes[0], color='steelblue')
        axes[0].set_title('Token Length Distribution')
        axes[0].set_xlabel('Number of Tokens')

        sns.histplot(df['char_length'], bins=40, kde=True, ax=axes[1], color='coral')
        axes[1].set_title('Character Length Distribution')
        axes[1].set_xlabel('Number of Characters')

        plt.tight_layout()
        plt.savefig(f"{output_dir}/text_length_distribution.png")
        plt.close()

        print(f"[*] Avg token length : {df['token_length'].mean():.1f}")
        print(f"[*] Avg char  length : {df['char_length'].mean():.1f}")

        # Most frequent words (top 20)
        all_words = ' '.join(df[text_col].fillna('').astype(str)).split()
        word_freq = Counter(all_words).most_common(20)
        words, freqs = zip(*word_freq)

        plt.figure(figsize=(12, 6))
        sns.barplot(x=list(freqs), y=list(words), palette='Blues_r')
        plt.title('Top 20 Most Frequent Words')
        plt.xlabel('Frequency')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/top_words.png")
        plt.close()

        # N-grams analysis (bigrams)
        bigram_vec = CountVectorizer(ngram_range=(2, 2), max_features=20,
                                     stop_words='english')
        bigram_vec.fit(df[text_col].fillna('').astype(str))
        bigram_counts = bigram_vec.transform(
            df[text_col].fillna('').astype(str)
        ).toarray().sum(axis=0)
        bigrams = bigram_vec.get_feature_names_out()
        bigram_df = pd.DataFrame({'bigram': bigrams, 'count': bigram_counts})
        bigram_df = bigram_df.sort_values('count', ascending=False)

        plt.figure(figsize=(12, 6))
        sns.barplot(x='count', y='bigram', data=bigram_df, palette='Purples_r')
        plt.title('Top 20 Bigrams (N-gram Analysis)')
        plt.xlabel('Frequency')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/bigram_analysis.png")
        plt.close()

        print("[*] N-gram (bigram) analysis complete.")

    print(f"--- EDA Complete. All plots saved to '{output_dir}/' ---")