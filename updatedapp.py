import streamlit as st
import os
import pandas as pd
import chromadb
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
import requests
from dotenv import load_dotenv
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import bcrypt
import datetime
import time
import schedule
from threading import Thread

# --- CONFIGURATION & ENVIRONMENT ---
load_dotenv()

USER_DATA_FILE = "user_data.csv"
PREF_FILE = "user_preferences.csv"
EMBEDDING_FILE = "faiss_index.bin"
NEWS_DB_PATH = "./news_db"
NEWS_DATASET = "cleaned_scrappednews.csv"
MODEL_NAME = "all-MiniLM-L6-v2"

# --- 1. ROBUST FILE INITIALIZATION ---
def init_files():
    file_configs = [
        (USER_DATA_FILE, ["email", "password_hash"]),
        (PREF_FILE, ["email", "preferred_categories", "summary_tone", "summary_length", "enable_emails"])
    ]
    for file_path, required_cols in file_configs:
        if not os.path.exists(file_path):
            pd.DataFrame(columns=required_cols).to_csv(file_path, index=False)
        else:
            df = pd.read_csv(file_path)
            missing_cols = [c for c in required_cols if c not in df.columns]
            if missing_cols:
                for col in missing_cols:
                    default_val = True if col == "enable_emails" else ""
                    df[col] = default_val
                df.to_csv(file_path, index=False)

init_files()

# --- 2. CACHED RESOURCES ---
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(MODEL_NAME, device='cpu', model_kwargs={"low_cpu_mem_usage": False})

@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path=NEWS_DB_PATH)

embedding_model = load_embedding_model()
chroma_client = get_chroma_client()
collection = chroma_client.get_or_create_collection(name="news_articles")

# --- 3. DATA LOADING ---
@st.cache_data
def load_news_dataset():
    if not os.path.exists(NEWS_DATASET):
        return pd.DataFrame(columns=["Title", "URL", "Category", "Published Date", "Cleaned Title"])
    df = pd.read_csv(NEWS_DATASET)
    df["Published Date"] = pd.to_datetime(df["Published Date"], errors='coerce')
    df["Cleaned Title"] = df["Cleaned Title"].fillna("")
    df["Title"] = df["Title"].fillna("Untitled")
    return df

news_df = load_news_dataset()

# --- 4. CORE UTILITIES ---
def build_faiss_index(df):
    dim = embedding_model.get_sentence_embedding_dimension()
    index = faiss.IndexFlatL2(dim)
    if df.empty: return index
    embeddings = []
    for idx, row in df.iterrows():
        text = f"{row['Title']}. {row['Cleaned Title']}"
        emb = embedding_model.encode(text).tolist()
        embeddings.append(emb)
    index.add(np.array(embeddings, dtype='float32'))
    faiss.write_index(index, EMBEDDING_FILE)
    return index

if os.path.exists(EMBEDDING_FILE):
    faiss_index = faiss.read_index(EMBEDDING_FILE)
else:
    faiss_index = build_faiss_index(news_df)

def get_preferences(email):
    pref_df = pd.read_csv(PREF_FILE)
    row = pref_df[pref_df.email == email]
    if row.empty: return [], "formal", "medium", True
    user_data = row.iloc[0]
    cats = str(user_data.get('preferred_categories', "")).split(";") if user_data.get('preferred_categories') else []
    return cats, user_data.get('summary_tone', "formal"), user_data.get('summary_length', "medium"), bool(user_data.get('enable_emails', True))

def save_preferences(email, categories, tone, length, enable_emails):
    pref_df = pd.read_csv(PREF_FILE)
    pref_df = pref_df[pref_df.email != email]
    new_pref = pd.DataFrame({"email": [email], "preferred_categories": [";".join(categories)], 
                             "summary_tone": [tone], "summary_length": [length], "enable_emails": [enable_emails]})
    pd.concat([pref_df, new_pref], ignore_index=True).to_csv(PREF_FILE, index=False)

def retrieve_similar_news(article_title, top_k=3):
    row = news_df[news_df.Title == article_title]
    if row.empty or faiss_index.ntotal == 0: return []
    emb = embedding_model.encode(f"{row.iloc[0]['Title']}. {row.iloc[0]['Cleaned Title']}").reshape(1, -1)
    k = min(top_k + 1, faiss_index.ntotal)
    D, I = faiss_index.search(emb.astype('float32'), k)
    return [news_df.iloc[idx]['Title'] for idx in I[0] if idx < len(news_df) and news_df.iloc[idx]['Title'] != article_title]

def generate_summary(title, content, similar, tone, length):
    try:
        api_key = os.getenv("COHERE_API_KEY")
        if not api_key: return "Error: COHERE_API_KEY missing."
        
        # Mapping length to specific instructions
        len_instruction = "in 2-3 sentences" if length == "short" else "in detail" if length == "detailed" else "in a concise paragraph"
        
        message = (f"Act as a professional news curator. Summarize the following news article.\n"
                   f"Tone: {tone}\nLength: {len_instruction}\nTitle: {title}\n"
                   f"Content: {content}\nContext from related news: {', '.join(similar)}")
        
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        # FIXED: Using a versioned model snapshot for 2026 stability
        data = {"model": "command-r-plus-08-2024", "message": message, "temperature": 0.3}
        
        response = requests.post("https://api.cohere.com/v1/chat", headers=headers, json=data)
        if response.status_code != 200: return f"API Error: {response.text}"
        return response.json().get("text", "No text generated.")
    except Exception as e: return f"System Error: {str(e)}"

def send_email(subject, body, to_email):
    try:
        smtp_server = os.getenv("SMTP_SERVER")
        smtp_port = int(os.getenv("SMTP_PORT", 587))
        smtp_user = os.getenv("SMTP_FROM_EMAIL")
        smtp_pw = os.getenv("SMTP_FROM_PASSWORD")
        
        if not all([smtp_server, smtp_user, smtp_pw]):
            return "Email Error: SMTP credentials not set in .env"

        msg = MIMEMultipart()
        msg['From'] = smtp_user
        msg['To'] = to_email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))
        
        server = smtplib.SMTP(smtp_server, smtp_port)
        server.starttls()
        server.login(smtp_user, smtp_pw)
        server.sendmail(smtp_user, to_email, msg.as_string())
        server.quit()
        return "Summary also sent to your email!"
    except Exception as e: return f"Email failed: {e}"

# --- 5. MAIN UI ---
def main():
    st.set_page_config(page_title="AI News Digest", layout="wide")
    if "logged_in" not in st.session_state: st.session_state.logged_in = False

    menu = st.sidebar.radio("Navigation", ["Login", "Register"] if not st.session_state.logged_in else ["Dashboard", "Preferences", "Logout"])

    if menu == "Register":
        e = st.text_input("Email"); p = st.text_input("Password", type="password")
        if st.button("Register"):
            df = pd.read_csv(USER_DATA_FILE)
            if e in df["email"].values: st.error("User exists")
            else:
                h = bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode()
                pd.concat([df, pd.DataFrame({"email":[e], "password_hash":[h]})]).to_csv(USER_DATA_FILE, index=False)
                st.success("Registered! Please login.")

    elif menu == "Login":
        e = st.text_input("Email"); p = st.text_input("Password", type="password")
        if st.button("Login"):
            df = pd.read_csv(USER_DATA_FILE)
            user = df[df["email"] == e]
            if not user.empty and bcrypt.checkpw(p.encode(), user.iloc[0]["password_hash"].encode()):
                st.session_state.logged_in, st.session_state.user_email = True, e
                st.rerun()
            else: st.error("Invalid credentials")

    elif menu == "Dashboard" and st.session_state.logged_in:
        st.title(f"📰 Welcome to your News Feed")
        if news_df.empty: st.warning("No articles found in dataset."); return
        
        dates = sorted(news_df["Published Date"].dropna().dt.date.unique(), reverse=True)
        d_sel = st.selectbox("Select Date", dates)
        
        # Get preferences for the current session user
        cats, tone, length, mail_enabled = get_preferences(st.session_state.user_email)
        
        day_news = news_df[news_df["Published Date"].dt.date == d_sel]
        if not day_news.empty:
            title = st.selectbox("Select an Article to Summarize", day_news["Title"].tolist())
            row = day_news[day_news.Title == title].iloc[0]
            
            if st.button("Generate Summary & Email Me"):
                with st.spinner("Processing..."):
                    sim = retrieve_similar_news(title)
                    summary = generate_summary(title, row["Cleaned Title"], sim, tone, length)
                    
                    # 1. Show summary on Dashboard
                    st.subheader("Article Summary")
                    st.info(summary)
                    
                    # 2. Automatically send email
                    email_status = send_email(f"Your News Summary: {title}", summary, st.session_state.user_email)
                    st.success(email_status)

    elif menu == "Preferences" and st.session_state.logged_in:
        st.header("Customization Settings")
        c_list = news_df["Category"].unique().tolist() if not news_df.empty else []
        cur_cats, cur_tone, cur_len, cur_mail = get_preferences(st.session_state.user_email)
        
        sel_cats = st.multiselect("Favorite Categories", c_list, default=[c for c in cur_cats if c in c_list])
        sel_tone = st.selectbox("Preferred Summary Tone", ["formal", "casual", "bullet points"], index=0)
        sel_len = st.radio("Summary Depth", ["short", "medium", "detailed"])
        sel_mail = st.checkbox("Receive automated summaries", value=cur_mail)
        
        if st.button("Save Preferences"):
            save_preferences(st.session_state.user_email, sel_cats, sel_tone, sel_len, sel_mail)
            st.success("Preferences updated!")

    elif menu == "Logout":
        st.session_state.logged_in = False
        st.rerun()

if __name__ == "__main__":
    main()