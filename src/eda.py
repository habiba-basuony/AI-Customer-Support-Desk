import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

def perform_eda(df, output_dir="plots"):
    os.makedirs(output_dir, exist_ok=True)
    print("--- Starting Exploratory Data Analysis (EDA) ---")

    # 1. Data Understanding
    print("[*] Data Shape:", df.shape)
    missing = df.isnull().sum()
    print("[*] Missing Values:\n", missing[missing > 0])
    print("[*] Duplicates:", df.duplicated().sum())

    # 2. Target Analysis
    plt.figure(figsize=(10, 6))
    sns.countplot(data=df, x='Ticket Type', palette='viridis')
    plt.title('Target Distribution (Class Imbalance Check)')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/target_distribution.png")
    plt.close()

    # 3. Numerical Feature Analysis
    if 'Customer Age' in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        sns.histplot(df['Customer Age'], kde=True, ax=axes[0], color='blue', bins=30)
        axes[0].set_title('Age Distribution (Histogram)')

        sns.boxplot(x=df['Customer Age'], ax=axes[1], color='orange')
        axes[1].set_title('Age Outliers Check (Boxplot)')

        plt.tight_layout()
        plt.savefig(f"{output_dir}/numerical_analysis_age.png")
        plt.close()

    # 4. Categorical Feature Analysis
    if 'Product Purchased' in df.columns:
        plt.figure(figsize=(12, 6))
        top_products = df['Product Purchased'].value_counts().nlargest(10)
        sns.barplot(x=top_products.values, y=top_products.index, palette='magma')
        plt.title('Top 10 Products Purchased')
        plt.xlabel('Count')
        plt.tight_layout()
        plt.savefig(f"{output_dir}/categorical_analysis_products.png")
        plt.close()

    print(f"--- EDA Complete. Plots saved to '{output_dir}/' ---")