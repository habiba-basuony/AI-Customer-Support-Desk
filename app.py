import gradio as gr
import pandas as pd
import numpy as np
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv
from groq import Groq
load_dotenv()
# -------------------------------------------------------------
# 1. Setup & Fast Training (Executes once on startup)
# -------------------------------------------------------------
print("Initializing AI Support System...")

# Load Data
df = pd.read_csv('data/customer_support_tickets.csv').drop_duplicates()
df['Ticket Subject'] = df['Ticket Subject'].fillna('')
df['Ticket Description'] = df['Ticket Description'].fillna('')
df['Full_Text'] = (df['Ticket Subject'] + " ") * 3 + df['Ticket Description']

# Target Mapping (4 Classes)
def map_target(row):
    ticket_type = str(row['Ticket Type']).lower()
    subject = str(row['Ticket Subject']).lower()
    if 'technical' in ticket_type: return 'Technical'
    elif 'billing' in ticket_type: return 'Billing'
    elif 'account' in subject: return 'Account'
    else: return 'Other'

df['Target'] = df.apply(map_target, axis=1)

# TF-IDF & Fast ML Model (For initial prediction)
print("Training ML Classifier & RAG Vectorizer...")
tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
X_vectors = tfidf.fit_transform(df['Full_Text'])
y = df['Target']

# We use Logistic Regression here because it trains in 1 second for the web app
ml_model = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
ml_model.fit(X_vectors, y)

# -------------------------------------------------------------
# 2. Main RAG & LLM Function
# -------------------------------------------------------------
# WARNING: Insert your free Groq API key here (https://console.groq.com/keys)

def process_ticket(subject, description):
    query_text = (str(subject) + " ") * 3 + str(description)
    query_vec = tfidf.transform([query_text])
    
    # 1. Classical ML Prediction
    prediction = ml_model.predict(query_vec)[0]
    
    # 2. RAG Retrieval (Find top 3 most similar past tickets)
    similarities = cosine_similarity(query_vec, X_vectors).flatten()
    top_3_idx = similarities.argsort()[-3:][::-1]
    
    context_tickets = ""
    for i, idx in enumerate(top_3_idx):
        score = similarities[idx] * 100
        if score > 5: # Only include if there is some relevance
            context_tickets += f"--- Past Ticket {i+1} (Similarity: {score:.1f}%) ---\n"
            context_tickets += f"Subject: {df.iloc[idx]['Ticket Subject']}\n"
            context_tickets += f"Description: {df.iloc[idx]['Ticket Description']}\n\n"
            
    if not context_tickets:
        context_tickets = "No highly similar past tickets found."

    # 3. LLM Generation (Groq)
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or api_key == "PUT_YOUR_API_KEY_HERE":
        llm_response = "⚠️ GROQ_API_KEY is missing. Please add it to app.py to enable LLM AI Resolution."
    else:
        try:
            client = Groq()
            prompt = f"""You are an expert AI Customer Support Agent.
            A user submitted a new ticket. Our ML model classified it as: {prediction}.
            
            New Ticket Subject: {subject}
            New Ticket Description: {description}
            
            Here are similar past tickets from our database for context (RAG):
            {context_tickets}
            
            Task:
            1. Validate if the ML classification ({prediction}) makes sense based on the text.
            2. Write a professional, empathetic, and helpful reply to the customer to resolve their issue. Use insights from the past tickets if relevant.
            
            Keep the response formatting clean, concise, and professional.
            """
            
            response = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model="llama-3.1-8b-instant", 
                temperature=0.5,
        )
            llm_response = response.choices[0].message.content
        except Exception as e:
            llm_response = f"LLM Error: {str(e)}"
            
    return prediction, context_tickets, llm_response
# -------------------------------------------------------------
# 3. Gradio Web Interface
# -------------------------------------------------------------
theme = gr.themes.Soft(
    primary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"]
)

with gr.Blocks(title="AI Support Desk", theme=theme) as demo:
    # titles
    gr.Markdown("<h1 style='text-align: center;'>🎧 Intelligent Customer Support Desk</h1>")
    gr.Markdown("<p style='text-align: center; font-size: 16px;'>End-to-End Pipeline: <b>Classical ML</b> for classification ➔ <b>RAG</b> for retrieval ➔ <b>LLM</b> for resolution.</p>")
    
    gr.Markdown("---") 
    
    # input
    with gr.Column():
        gr.Markdown("### 📥 Ticket Input")
        subj_input = gr.Textbox(label="Ticket Subject", placeholder="e.g., Cannot access my account...", lines=1)
        desc_input = gr.Textbox(label="Ticket Description", placeholder="Describe the problem in detail...", lines=4)
    
    # button
    submit_btn = gr.Button("Analyze & Resolve 🚀", variant="primary", size="lg")
    
    gr.Markdown("---")
    
    # output
    with gr.Column():
        gr.Markdown("#### 🤖 Phase 1: ML Prediction")
        class_output = gr.Textbox(label="Predicted Category", show_label=False, lines=1)
        
        gr.Markdown("#### 📚 Phase 2: RAG Context Retrieval")
        rag_output = gr.Textbox(label="Similar Past Tickets", show_label=False, lines=4)

        gr.Markdown("#### ✨ Phase 3: LLM Resolution Generation")
        llm_output = gr.Textbox(label="AI Agent Response (Groq LLaMA-3)", show_label=False, lines=7)
            
    submit_btn.click(
        fn=process_ticket,
        inputs=[subj_input, desc_input],
        outputs=[class_output, rag_output, llm_output]
    )

if __name__ == "__main__":
    demo.launch(inbrowser=True)