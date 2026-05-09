# 🎧 Intelligent Customer Support Desk (NLP, ML, RAG & LLM)

An End-to-End AI pipeline designed to automate customer support ticket classification and resolution generation. This project demonstrates a hybrid AI approach, combining classical Machine Learning with modern Retrieval-Augmented Generation (RAG) and Large Language Models (LLMs) to overcome data limitations and provide highly accurate customer support.

## 🌟 Key Highlights & Engineering Approach
During the Exploratory Data Analysis (EDA) and classical ML training phase, it was discovered that the open-source dataset contained **synthetic and randomly distributed labels**, limiting classical models (like SVM and AdaBoost) to a maximum accuracy of ~60%. 

Instead of manipulating the data to force a fake high accuracy, this pipeline implements a **Hybrid System**:
1. **Classical ML (Logistic Regression / TF-IDF):** Provides an initial baseline classification.
2. **RAG (Cosine Similarity):** Retrieves the top 3 most similar historical tickets as context.
3. **GenAI (Groq LLaMA-3):** Analyzes the ticket + historical context to intelligently validate/correct the ML classification and generate a highly empathetic, accurate, and professional response.

## 🛠️ Tech Stack
* **Data Processing:** Pandas, NumPy, Scikit-Learn (TF-IDF)
* **Classical ML:** Logistic Regression, SVM, AdaBoost
* **Advanced AI:** RAG Architecture, Groq API (LLaMA-3 8B)
* **Deployment & UI:** Gradio

## 🚀 How to Run Locally

1. **Clone the repository:**
```bash
git clone [https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git](https://github.com/YOUR_GITHUB_USERNAME/YOUR_REPO_NAME.git)
cd YOUR_REPO_NAME
```

2. **Install dependencies:**
```bash
pip install pandas numpy scikit-learn gradio python-dotenv groq
```

3. **Environment Setup:**
* Create a `.env` file in the root directory.
* Add your free Groq API key:
```text
GROQ_API_KEY=gsk_your_api_key_here
```

4. **Launch the App:**
```bash
python app.py
```

---
*Developed by Habiba Ahmed Basuony | AI/ML Engineer*