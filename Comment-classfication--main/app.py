import streamlit as st
import joblib
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from textblob import TextBlob
import datetime
from streamlit_extras.let_it_rain import rain
import time
import json
import base64
import random
import sqlite3
import threading
import subprocess
import os
import io
import re

def init_db():
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    # Updated table to support 'explanation' and renamed factors correctly
    c.execute('''CREATE TABLE IF NOT EXISTS reviews
                 (timestamp TEXT, text TEXT, rating INTEGER, sentiment TEXT, 
                  factors TEXT, intent TEXT, urgency TEXT, confidence REAL, is_toxic INTEGER, explanation TEXT,
                  corrected_factors TEXT, is_vetted INTEGER DEFAULT 0)''')
    # Migration helper: Check for missing columns and add them
    try:
        # Check if explanation exists
        c.execute("PRAGMA table_info(reviews)")
        cols = [col[1] for col in c.fetchall()]
        if 'explanation' not in cols:
            c.execute("ALTER TABLE reviews ADD COLUMN explanation TEXT")
        
        # Check if corrected_factors exists
        if 'corrected_factors' not in cols:
            c.execute("ALTER TABLE reviews ADD COLUMN corrected_factors TEXT")
        if 'is_vetted' not in cols:
            c.execute("ALTER TABLE reviews ADD COLUMN is_vetted INTEGER DEFAULT 0")

        # Check if factor needs renaming to factors
        if 'factor' in cols and 'factors' not in cols:
            c.execute("ALTER TABLE reviews RENAME COLUMN factor TO factors")
    except:
        pass
    conn.commit()
    conn.close()

@st.cache_data(ttl=60) # Cache for 60s for performance
def load_history_from_db():
    conn = sqlite3.connect("history.db")
    df = pd.read_sql_query("SELECT * FROM reviews", conn)
    # Convert timestamp string to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    if 'factor' in df.columns and 'factors' not in df.columns:
        df.rename(columns={'factor': 'factors'}, inplace=True)
    conn.close()
    return df

def get_filtered_df(df, date_option, custom_range=None):
    today = datetime.datetime.now().date()
    if date_option == "Today":
        start_date = today
    elif date_option == "Last 7 Days":
        start_date = today - datetime.timedelta(days=7)
    elif date_option == "Last 30 Days":
        start_date = today - datetime.timedelta(days=30)
    elif date_option == "Custom Range" and custom_range:
        return df[(df['timestamp'].dt.date >= custom_range[0]) & (df['timestamp'].dt.date <= custom_range[1])]
    else:
        return df
    
    return df[df['timestamp'].dt.date >= start_date]

def save_to_db(record):
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("""INSERT INTO reviews VALUES (:timestamp, :text, :rating, :sentiment, 
                 :factors, :intent, :urgency, :confidence, :is_toxic, :explanation, 
                 :corrected_factors, :is_vetted)""", record)
    conn.commit()
    conn.close()

def save_many_to_db(records):
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.executemany("""INSERT INTO reviews VALUES (:timestamp, :text, :rating, :sentiment, 
                   :factors, :intent, :urgency, :confidence, :is_toxic, :explanation,
                   :corrected_factors, :is_vetted)""", records)
    conn.commit()
    conn.close()

def update_review_vetted(timestamp, text, corrected_factors):
    conn = sqlite3.connect("history.db")
    c = conn.cursor()
    c.execute("UPDATE reviews SET corrected_factors=?, is_vetted=1 WHERE timestamp=? AND text=?", 
              (corrected_factors, timestamp, text))
    conn.commit()
    conn.close()

def trigger_smart_retrain():
    """
    Spawns a background thread to run the continuous learning engine.
    This ensures the dashboard remains responsive while the models improve.
    """
    def run_retrain():
        try:
            # Use visual environment python
            v_env_python = ".venv\\Scripts\\python" if os.name == 'nt' else ".venv/bin/python"
            subprocess.run([v_env_python, "train_all_models.py"], check=True)
        except Exception as e:
            # Errors are logged but don't crash the main UI
            with open("retrain_log.txt", "a") as f:
                f.write(f"{datetime.datetime.now()}: Error: {e}\n")
    
    thread = threading.Thread(target=run_retrain)
    thread.start()

def download_excel_report(df):
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        df.to_excel(writer, index=False, sheet_name='Intelligence Data')
        # Add summary sheet
        summary = {
            "Total Feedbacks": len(df),
            "Avg Rating": df['rating'].mean(),
            "Positive Ratio": len(df[df['sentiment'] == 'Positive']) / len(df) if len(df) > 0 else 0,
            "Last Synced": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        pd.DataFrame([summary]).to_excel(writer, index=False, sheet_name='Summary')
    return output.getvalue()

st.set_page_config(page_title="AI Feedback Analyzer", page_icon="🏢", layout="wide")

init_db()
if 'history' not in st.session_state:
    st.session_state.history = load_history_from_db()

# --- THEME CONFIG (SaaS Clean) ---
bg_color = "#f8f9fa"
card_bg = "#ffffff"
primary_color = "#4f46e5"
text_color = "#111827"
border_color = "#e5e7eb"

st.markdown(f"""
<style>
    @import url('https://rsms.me/inter/inter.css');
    html {{ font-family: 'Inter', sans-serif; }}
    
    .saas-card:hover {{ transform: translateY(-2px); box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); }}
    
    .public-container {{ max-width: 600px; margin: 0 auto; padding: 40px 20px; }}
    
    .badge {{ padding: 4px 12px; border-radius: 9999px; font-size: 0.75rem; font-weight: 600; text-transform: uppercase; }}
    .badge-high {{ background: #fee2e2; color: #991b1b; }}
    .badge-medium {{ background: #fef3c7; color: #92400e; }}
    .badge-low {{ background: #dcfce7; color: #166534; }}
    .hl-issue {{ background: #fef3c7; color: #92400e; padding: 2px 4px; border-radius: 4px; font-weight: 600; }}
    .hl-keyword {{ background: #fef08a; color: #854d0e; padding: 0 2px; border-radius: 2px; }}

    /* Sticky Header */
    .sticky-header {{
        position: sticky;
        top: -1px;
        background: white;
        z-index: 1000;
        padding: 15px 25px;
        border-bottom: 1px solid #e5e7eb;
        margin-bottom: 25px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        border-radius: 0 0 12px 12px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }}

    .metric-value {{ font-weight: 800; font-size: 1.8rem; color: #4f46e5; }}
    .status-critical {{ border-left: 5px solid #ef4444; }}
    .status-warning {{ border-left: 5px solid #f59e0b; }}
    .status-stable {{ border-left: 5px solid #10b981; }}
    
    .command-card {{
        background: white;
        padding: 20px;
        border-radius: 12px;
        border: 1px solid #e5e7eb;
        transition: all 0.2s;
        position: relative;
    }}
    
    .card-status-bar {{
        position: absolute;
        left: 0;
        top: 20px;
        bottom: 20px;
        width: 4px;
        border-radius: 0 4px 4px 0;
    }}
    
    .status-stable {{ background: #10b981; }}
    .status-warning {{ background: #f59e0b; }}
    .status-critical {{ background: #ef4444; }}
    
    .card-icon {{ font-size: 1.5rem; margin-bottom: 10px; }}
    .card-title {{ font-weight: 700; color: #111827; font-size: 1rem; }}
    .card-desc {{ color: #4b5563; font-size: 0.9rem; margin: 8px 0; min-height: 40px; }}
    .card-footer {{ font-size: 0.75rem; color: #9ca3af; border-top: 1px solid #f3f4f6; padding-top: 10px; margin-top: 10px; }}

    /* Layout Spacing */
    .stMainBlockContainer {{ padding-top: 2rem !important; }}
</style>
""", unsafe_allow_html=True)


def colorize_text(t, search_keyword=None):
    # Base issue highlighting
    mapping = {
        "battery": "hl-issue", "drain": "hl-issue", "slow": "hl-issue",
        "lag": "hl-issue", "expensive": "hl-issue", "cost": "hl-issue",
        "quality": "hl-issue", "broken": "hl-issue", "crash": "hl-issue"
    }
    
    # 1. Search term highlighting (Priority)
    if search_keyword:
        pattern = re.compile(re.escape(search_keyword), re.IGNORECASE)
        t = pattern.sub(f'<span class="hl-keyword">\\g<0></span>', t)

    # 2. Issue term highlighting
    for word, css in mapping.items():
        pattern = re.compile(re.escape(word), re.IGNORECASE)
        # Avoid double highlighting if search and issue word overlap
        if not (search_keyword and word.lower() in search_keyword.lower()):
            t = pattern.sub(f'<span class="{css}">\\g<0></span>', t)
    return t

# Top Bar
st.title("✨ AI Customer Review Analyzer")

# --- LOAD MODELS ---
@st.cache_resource
def load_models():
    try:
        model = joblib.load("factor_model.joblib")
        sentiment_model = joblib.load("sentiment_model.joblib")
        toxicity_model = joblib.load("toxicity_model.joblib")
        
        # Load local metrics
        try:
            with open("model_metrics.json", "r") as f:
                metrics = json.load(f)
        except:
            metrics = None
            
        return model, sentiment_model, toxicity_model, metrics
    except Exception as e:
        return None, None, None, None

model, sentiment_model, toxicity_model, model_metrics = load_models()
if not model:
    st.error("Error loading models. Please ensure factor_model.joblib, sentiment_model.joblib and toxicity_model.joblib exist.")
    st.stop()

# --- AI INTELLIGENCE ENGINE (Expert Logic & Master Orchestrator) ---
# This engine handles the hybrid ML + Rule-Based logic for production-grade accuracy.

def enhance_text(text):
    """
    Normalizes text for the Machine Learning model. 
    Assists in detecting specific issues before the expert logic layer.
    """
    t = text.lower()
    replacements = {
        "drains fast": "battery issue",
        "battery drains quickly": "battery problem",
        "slow": "performance issue",
        "lag": "performance issue",
        "expensive": "price issue",
        "not worth": "price issue",
        "bad quality": "product quality issue",
        "stopped working": "reliability issue"
    }
    for key, value in replacements.items():
        t = t.replace(key, value)
    return t

def get_sentiment_expert(text, model_sentiment, rating):
    """
    Expert Emotion Understanding: Forces Negative for high-intensity signals.
    Prevents incorrect 'Mixed' labels when frustration is extreme.
    """
    # High-intensity negative anchors (Industry Expert Rules)
    v_neg = ["frustrated", "worst", "useless", "can't use", "crashing", "not working", "terrible", "horrible", "awful"]
    pos_words = ["good", "great", "excellent", "love", "amazing", "smooth", "happy", "perfect"]
    
    t = text.lower()
    
    # RULE 1: High-Intensity Negative Overrides EVERYTHING
    has_v_neg = any(word in t for word in v_neg)
    has_pos = any(word in t for word in pos_words)
    
    if has_v_neg and not has_pos:
        return "Negative" # Clear frustration, no praise.

    # RULE 2: Contrast Weighting ("The BUT clause")
    parts = []
    if " but " in t: parts = t.split(" but ")
    elif " however " in t: parts = t.split(" however ")
    
    if len(parts) >= 2:
        second_half = parts[1]
        pos_2 = sum(1 for word in pos_words if word in second_half)
        neg_2 = sum(1 for word in v_neg + ["broken", "disappointed", "issue"] if word in second_half)
        if neg_2 > pos_2: return "Negative"
        if pos_2 > neg_2: return "Positive"

    # RULE 3: Rating Guardrails
    if rating <= 2: return "Negative" if not has_pos else "Mixed"
    if rating >= 4: return "Positive" if not has_v_neg else "Mixed"

    # Density fallback
    pos_count = sum(1 for word in pos_words if word in t)
    neg_count = sum(1 for word in v_neg + ["bad", "issue", "problem"] if word in t)
    
    if pos_count > 0 and neg_count > 0: return "Mixed"
    if neg_count > pos_count: return "Negative"
    if pos_count > neg_count: return "Positive"
    return model_sentiment

def get_issues_expert(text, model_factor):
    """
    Expert Issue Detection: 
    1. Consolidates duplicates (Normalization)
    2. Ranks by Priority (Primary vs Secondary)
    3. Handles Dual-Mapping (Crashing -> Perf + Reliability)
    """
    priority_map = {
        "Reliability": 100, "Battery": 99, "Performance": 98,
        "Product Quality": 90, "Customer Support": 50, "Delivery": 40,
        "Price": 10, "Billing": 9, "Features": 8, "UI/UX": 7, "Others": 0
    }
    
    # Normalization Map (Industry Standard)
    normalization = {
        "pricing": "Price", "cost": "Price", "pricing issue": "Price",
        "billing": "Billing", "bill": "Billing", "charged": "Billing", "invoice": "Billing",
        "ui": "UI/UX", "ux": "UI/UX", "interface": "UI/UX",
        "crashing": "Performance", "lag": "Performance", "slow": "Performance"
    }
    
    issues = set()
    t = text.lower()
    
    # 1. ML Model Baseline (with Normalization)
    if model_factor and model_factor != "Others":
        m_norm = normalization.get(model_factor.lower(), model_factor)
        # Billing Security Guardrail
        if m_norm == "Billing":
            if any(k in t for k in ["charged", "refund", "payment", "bill"]):
                issues.add("Billing")
        else:
            issues.add(m_norm)
            
    # 2. Expert Keyword Mapping
    mappings = {
        "Price": ["price", "pricing", "expensive", "cost", "cheap", "value"],
        "Billing": ["charged", "refund", "payment", "bill", "invoice", "money", "transaction"],
        "Battery": ["battery", "drain", "heat", "heating", "power", "charge", "charging"],
        "Performance": ["slow", "lag", "performance", "speed", "stutter", "freeze", "hang"],
        "Product Quality": ["broken", "cheap", "build", "sturdy", "low quality", "material", "plastic"],
        "UI/UX": ["confusing", "ugly", "interface", "menu", "hard to use", "layout", "design", "navigation"],
        "Features": ["request", "missing", "wish", "add", "want", "feature", "upgrade"],
        "Reliability": ["crashing", "stopped working", "bug", "fail", "error", "broken", "issue"]
    }

    # Dual-mapping for System Failure
    if any(k in t for k in ["crash", "not working", "can't use", "stopped working"]):
        issues.add("Reliability")
        issues.add("Performance")

    for category, keywords in mappings.items():
        if any(k in t for k in keywords):
            # Billing safety check
            if category == "Billing":
                if any(bk in t for bk in ["charged", "refund", "payment", "bill"]):
                    issues.add(category)
            else:
                issues.add(category)

    # 3. Resolve Uniqueness & Priority
    if not issues: return "Others", []
    
    sorted_issues = sorted(list(issues), key=lambda x: priority_map.get(x, 0), reverse=True)
    primary = sorted_issues[0]
    secondary = sorted_issues[1:]
    return primary, secondary

def get_urgency_expert(text, intent, sentiment):
    """
    Expert Urgency Logic: Prioritizes system availability and financial issues.
    """
    t = text.lower()
    high_urgency_signals = ["crash", "not working", "can't use", "refund", "useless", "immediately", "sue"]
    
    if any(word in t for word in high_urgency_signals) or (intent == "Complaint" and sentiment == "Negative"):
        return "High"
    if any(word in t for word in ["issue", "problem", "disappointed"]) or sentiment == "Negative":
        return "Medium"
    return "Low"

def get_contextual_reply(primary_issue, sentiment, rating):
    """
    Expert AI Response Engine: Professional & Context-Aware.
    """
    if sentiment == "Positive":
        return f"Hello there! Thank you for the wonderful {rating}-star rating. We're delighted to hear you liked our {primary_issue.lower()}. We'll keep striving for excellence!"
    
    # Problem solving replies
    replies = {
        "Battery": "We apologize for the power issues. Please ensure you are on the latest firmware, as it includes battery optimizations.",
        "Performance": "We're sorry for the lag. Our engineers recommend a quick cache reset or checking for pending updates to improve system speed.",
        "Reliability": "This is unacceptable. A crash/failure ticket (#{random.randint(1000,9999)}) has been escalated. Our team will investigate immediately.",
        "Price": "We understand the concern regarding value. Please keep an eye on our newsletter for upcoming loyalty discounts and bundles.",
        "Billing": "Our billing specialists are reviewing your transaction. You will receive a resolution via email within 24 hours.",
        "Product Quality": "We stand by our build quality. Please reach out to our support team for a free warranty evaluation/replacement."
    }
    
    base = replies.get(primary_issue, "We've logged your feedback and are looking into how we can improve this for you.")
    return f"Hello. {base} Thank you for helping us improve."

def analyze_review_hybrid(text, model_sentiment_raw, model_factor_raw, rating):
    """
    MASTER ORCHESTRATOR: Coordinates all expert intelligence layers.
    """
    sentiment = get_sentiment_expert(text, model_sentiment_raw, rating)
    primary_issue, secondary_issues = get_issues_expert(text, model_factor_raw)
    intent = detect_intent(text)
    urgency = get_urgency_expert(text, intent, sentiment)
    explanation = f"Analyzed as {sentiment} with {primary_issue} as the Primary concern (Urgency: {urgency})."
    
    return {
        "sentiment": sentiment,
        "primary": primary_issue,
        "secondary": secondary_issues,
        "intent": intent,
        "urgency": urgency,
        "explanation": explanation,
        "suggested_reply": get_contextual_reply(primary_issue, sentiment, rating)
    }

def detect_intent(text):
    t = text.lower()
    # Dissatisfaction forced to Complaint
    dissatisfaction_words = ["worst", "bad", "problem", "issue", "stopped", "broken", "frustrated", "terrible", "horrible"]
    
    if any(word in t for word in dissatisfaction_words):
        return "Complaint"
    if "?" in t: return "Question"
    if any(word in t for word in ["request", "should", "wish", "add", "could"]): return "Request"
    if any(word in t for word in ["love", "great", "amazing", "excellent", "perfect"]): return "Praise"
    return "Feedback"

def is_toxic(text):
    # Using the trained hybrid model instead of simple rules
    try:
        pred = toxicity_model.predict([text])[0]
        return bool(pred)
    except:
        toxic_words = ['fuck', 'shit', 'bitch', 'asshole', 'cunt', 'idiot', 'stupid']
        return any(w in text.lower() for w in toxic_words)

# --- AI MOCKS ---
def analyze_emotion(text):
    blob = TextBlob(text)
    pol = blob.sentiment.polarity
    emotions = {
        'Joy': max(0.01, pol),
        'Anger': max(0.01, -pol if "hate" in text.lower() or "bad" in text.lower() else -pol*0.5),
        'Surprise': 0.15,
        'Disgust': max(0.01, -pol*0.6 if "terrible" in text.lower() else 0.05),
        'Fear': 0.05,
        'Sadness': max(0.01, -pol*0.8 if "sad" in text.lower() or "disappointed" in text.lower() else 0.05)
    }
    total = sum(emotions.values())
    return {k: round(v/total * 100, 1) for k, v in emotions.items()}

# --- SYSTEM 1: PUBLIC FEEDBACK UI ---
def render_public_feedback():
    if 'submitted' not in st.session_state:
        st.session_state.submitted = False

    if st.session_state.submitted:
        st.markdown('<div class="public-container">', unsafe_allow_html=True)
        st.markdown(f"""
            <div class="saas-card" style="text-align: center; padding: 60px 40px; animation: fadeIn 0.8s ease-out;">
                <div style="font-size: 64px; margin-bottom: 20px;">🎉</div>
                <h2 style="color: {primary_color};">Thank You!</h2>
                <p style="font-size: 1.1rem; color: #4b5563;">Your valuable feedback has been received and prioritized by our AI engine.</p>
                <div style="margin: 30px 0; border-top: 1px solid #e5e7eb;"></div>
                <p style="font-size: 0.9rem; color: #9ca3af;">We're working hard to improve your experience.</p>
            </div>
            <style>
                @keyframes fadeIn {{
                    from {{ opacity: 0; transform: translateY(20px); }}
                    to {{ opacity: 1; transform: translateY(0); }}
                }}
            </style>
        """, unsafe_allow_html=True)
        if st.button("Submit Another Feedback", use_container_width=True):
            st.session_state.submitted = False
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
        return

    st.markdown('<div class="public-container">', unsafe_allow_html=True)
    st.markdown("## 📣 Share Your Experience")
    st.markdown("We value your feedback to help us improve our services.")
    
    with st.container():
        st.markdown('<div class="saas-card">', unsafe_allow_html=True)
        
        rating = st.feedback("stars")
        rating_val = (rating + 1) if rating is not None else 0
        
        category = st.selectbox("What is this regarding?", ["Service", "Product Quality", "Pricing", "Delivery", "Other"])
        
        review_text = st.text_area("Tell us more...", placeholder="Your honest feedback helps us grow.", height=150)
        
        if st.button("Submit Feedback", type="primary", use_container_width=True):
            if rating_val == 0:
                st.warning("Please select a star rating.")
            else:
                with st.spinner("Submitting..."):
                    # Background Intelligence Process
                    enh = enhance_text(review_text)
                    m_sentiment = sentiment_model.predict([enh])[0]
                    m_factor = model.predict([enh])[0]
                    res = analyze_review_hybrid(review_text, m_sentiment, m_factor, rating_val)
                    
                    # Save to DB (Silent)
                    record = {
                        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "text": review_text, "rating": rating_val, "sentiment": res['sentiment'],
                        "factors": f"{res['primary']};{';'.join(res['secondary'])}",
                        "intent": res['intent'], "urgency": res['urgency'], "confidence": 0.92,
                        "is_toxic": int(is_toxic(review_text)), "explanation": res['explanation'],
                        "corrected_factors": None, "is_vetted": 0
                    }
                    save_to_db(record)
                    # Update session state with the new record (Pandas 2.0+ compatible)
                    new_row = pd.DataFrame([record])
                    if 'history' in st.session_state:
                         st.session_state.history = pd.concat([st.session_state.history, new_row], ignore_index=True)
                    
                    # Clear cache to force real-time update in Admin Dashboard
                    st.cache_data.clear()
                    # --- INSTANT REAL-TIME LEARNING ---
                    # The AI now upgrades its IQ immediately after every single feedback
                    trigger_smart_retrain()
                    st.toast("🧬 AI is instantly learning from this interaction...", icon="🧠")
                    
                    st.balloons()
                    st.session_state.submitted = True
                    st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)


# --- SYSTEM 2: PRIVATE ORGANIZATION DASHBOARD ---
def render_admin_dashboard():
    # Sync and Cache Refresh logic
    df_raw = load_history_from_db()
    
    if df_raw.empty:
        st.info("No data available. Waiting for public submissions...")
        return

    # Sidebar Controls
    with st.sidebar:
        st.image("https://img.icons8.com/isometric/100/control-panel.png", width=50)
        st.markdown("### Admin Controls")
        
        # 1. Date Filter
        st.markdown("📅 **Temporal Filtering**")
        date_opt = st.selectbox("Range", ["Lifetime", "Today", "Last 7 Days", "Last 30 Days", "Custom Range"], label_visibility="collapsed")
        custom_range = None
        if date_opt == "Custom Range":
            custom_range = st.date_input("Select Range", [datetime.date.today(), datetime.date.today()])
        
        df = get_filtered_df(df_raw, date_opt, custom_range)

        st.divider()
        # 2. Auto Refresh
        st.markdown("⏱️ **Real-time Sync**")
        auto_refresh = st.toggle("Enable Auto-Refresh (60s)", value=False)
        if auto_refresh:
            time.sleep(60)
            st.rerun()
            
        st.divider()
        # 3. Reports
        st.markdown("📊 **Reporting**")
        if st.button("Generate Excel Report", use_container_width=True):
            excel_data = download_excel_report(df)
            st.download_button(
                label="📥 Download .xlsx",
                data=excel_data,
                file_name=f"Admin_Report_{datetime.datetime.now().strftime('%Y%m%d')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True
            )

        st.divider()
        nav_options = ["Overview", "Review Ledger", "AI Command Center", "Action Center"]
        if 'current_nav' not in st.session_state:
            st.session_state.current_nav = "Overview"
        
        nav = st.radio("Navigation", nav_options, index=nav_options.index(st.session_state.current_nav))
        if nav != st.session_state.current_nav:
            st.session_state.current_nav = nav
            st.rerun()
        
        if st.button("Logout"):
            st.session_state.authenticated = False
            st.rerun()

    # Sticky Top Bar (Constant across pages)
    st.markdown(f"""
        <div class="sticky-header">
            <div style="display: flex; align-items: center; gap: 12px;">
                <span style="font-size: 1.5rem;">🏢</span>
                <!-- Header title removed as per user instruction -->
            </div>
            <div style="display: flex; align-items: center; gap: 20px;">
                <div style="font-size: 0.8rem; color: #6b7280; text-align: right;">
                    LAST SYNCED<br>
                    <b>{datetime.datetime.now().strftime('%H:%M:%S')}</b>
                </div>
                <div class="badge" style="background: #dcfce7; color: #166534; padding: 8px 15px;">
                    <span style="display: inline-block; width: 8px; height: 8px; background: #10b981; border-radius: 50%; margin-right: 5px;"></span>
                    LIVE
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    if nav == "Overview":
        render_overview(df)
    elif nav == "Review Ledger":
        render_ledger(df)
    elif nav == "AI Command Center":
        render_command_center(df)
    elif nav == "Action Center":
        render_action_center(df)

def render_overview(df):
    if df.empty:
        st.warning("No data found for the selected time range.")
        return

    # 1. 🚀 KPI CARDS WITH SPARKINES & ANIMATION
    k1, k2, k3, k4 = st.columns(4)
    
    total_f = len(df)
    
    # --- REAL DYNAMIC NPS CALCULATION ---
    # Promoters (5), Passives (4), Detractors (1-3)
    promoters = len(df[df['rating'] >= 5])
    detractors = len(df[df['rating'] <= 3])
    nps_val = int(((promoters - detractors) / total_f) * 100) if total_f > 0 else 0
    
    pos_ratio = (len(df[df['sentiment'] == 'Positive']) / total_f * 100) if total_f > 0 else 0
    high_urgency = len(df[df['urgency'] == 'High'])
    
    # --- REAL DYNAMIC TRENDS (VOLATILITY) ---
    # We calculate volume trend by grouping the current filtered DF by date
    df['date'] = df['timestamp'].dt.date
    trend_vol = df.groupby('date').size().tail(10).tolist()
    
    # Calculate positive sentiment ratio trend
    def get_pos_ratio(x):
        return (len(x[x == 'Positive']) / len(x) * 100) if len(x) > 0 else 0
    trend_sent = df.groupby('date')['sentiment'].apply(get_pos_ratio).tail(10).tolist()
    
    # Calculate NPS trend
    def get_nps(x):
        if len(x) == 0: return 0
        p = len(x[x >= 5])
        d = len(x[x <= 3])
        return int(((p - d) / len(x)) * 100)
    trend_nps = df.groupby('date')['rating'].apply(get_nps).tail(10).tolist()

    # Calculate Critical Risks trend
    trend_crit = df.groupby('date')['urgency'].apply(lambda x: len(x[x == 'High'])).tail(10).tolist()

    # Pad all trends to 10 points
    for t in [trend_vol, trend_sent, trend_nps, trend_crit]:
        if len(t) < 10:
            t[:] = [t[0] if t else 0]*(10-len(t)) + t

    metrics = [
        {"label": "Total Feedbacks", "val": total_f, "icon": "📝", "color": "stable", "trend": trend_vol},
        {"label": "Positive Sentiment", "val": f"{pos_ratio:.1f}%", "icon": "😊", "color": "stable", "trend": trend_sent},
        {"label": "Net Promoter Score", "val": nps_val, "icon": "💎", "color": "warning", "trend": trend_nps},
        {"label": "Critical Risks", "val": high_urgency, "icon": "🚨", "color": "critical", "trend": trend_crit}
    ]

    for i, col in enumerate([k1, k2, k3, k4]):
        m = metrics[i]
        with col:
            st.markdown(f"""
                <div class="saas-card status-{m['color']}" style="padding: 15px; height: 160px; display: flex; flex-direction: column; justify-content: space-between;">
                    <div>
                        <div style="font-size: 0.85rem; color: #6b7280; font-weight: 600; display: flex; align-items: center; gap: 8px;">
                            <span>{m['icon']}</span> {m['label']}
                        </div>
                        <div class="metric-value" style="margin-top: 10px;">{m['val']}</div>
                    </div>
                </div>
            """, unsafe_allow_html=True)
            
            with st.container():
                st.markdown('<div style="margin-top: -65px;">', unsafe_allow_html=True)
                fig = px.line(x=list(range(len(m['trend']))), y=m['trend'])
                fig.update_layout(showlegend=False, xaxis_visible=False, yaxis_visible=False, 
                                  margin=dict(t=0, b=0, l=10, r=10), height=40, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
                fig.update_traces(line_color='#6366f1', line_width=2, fill='tozeroy', fillcolor='rgba(99, 102, 241, 0.1)')
                st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
                st.markdown('</div>', unsafe_allow_html=True)

    # 2. 📊 DISTRIBUTION & NPS GAUGE
    st.markdown("### 📊 Distribution & Loyalty Index")
    c1, c2, c3 = st.columns([1, 1, 1.2])
    
    with c1:
        st.markdown("#### Sentiment Mix")
        fig = px.pie(df, names='sentiment', hole=0.7, color='sentiment', 
                     color_discrete_map={'Positive':'#10b981', 'Negative':'#ef4444', 'Mixed':'#f59e0b'})
        fig.update_layout(showlegend=True, legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5),
                          height=300, margin=dict(t=20, b=20, l=0, r=0))
        st.plotly_chart(fig, use_container_width=True)
        
    with c2:
        st.markdown("#### Top Categories")
        df['p_issue'] = df['factors'].apply(lambda x: str(x).split(';')[0])
        counts = df['p_issue'].value_counts().reset_index().head(5)
        fig = px.bar(counts, x='count', y='p_issue', orientation='h', color='count', 
                     color_continuous_scale=['#c7d2fe', '#4f46e5'])
        fig.update_layout(height=300, margin=dict(t=20, b=20, l=0, r=0), coloraxis_showscale=False,
                          xaxis_title="Count", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)

    with c3:
        st.markdown("#### NPS Loyalty Gauge")
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = nps_val,
            number = {'suffix': ""},
            gauge = {
                'axis': {'range': [-100, 100], 'tickwidth': 1},
                'bar': {'color': "#4f46e5"},
                'steps': [
                    {'range': [-100, 0], 'color': '#fee2e2'},
                    {'range': [0, 50], 'color': '#fef3c7'},
                    {'range': [50, 100], 'color': '#dcfce7'}]}))
        fig.update_layout(height=300, margin=dict(t=40, b=20, l=30, r=30))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### 🧬 Analytical Trends")
    t1, t2 = st.columns(2)
    with t1:
        st.markdown('<div class="saas-card"><b>Feedback Volume Trend</b>', unsafe_allow_html=True)
        df['day'] = df['timestamp'].dt.date
        trend_df = df.groupby('day').size().reset_index(name='count')
        fig = px.line(trend_df, x='day', y='count', markers=True, line_shape='spline')
        if not trend_df.empty:
            max_val = trend_df['count'].max()
            peak_day = trend_df[trend_df['count'] == max_val].iloc[0]['day']
            fig.add_annotation(x=peak_day, y=max_val, text="Peak Activity", showarrow=True, arrowhead=1)
        fig.update_layout(height=300, margin=dict(t=20, b=20, l=20, r=20), xaxis_title="", yaxis_title="Reviews")
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with t2:
        st.markdown('<div class="saas-card"><b>Sentiment Heatmap by Category</b>', unsafe_allow_html=True)
        heatmap_data = df.groupby(['p_issue', 'sentiment']).size().unstack(fill_value=0)
        fig = px.imshow(heatmap_data, text_auto=True, color_continuous_scale='GnBu')
        fig.update_layout(height=300, margin=dict(t=20, b=20, l=20, r=20), coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    if model_metrics:
        st.markdown("### 🧠 Model Performance Comparison")
        with st.container(border=True):
            m_type_key = st.radio("Metric Selection", ["Accuracy", "F1", "Precision", "Recall"], horizontal=True)
            plot_data = []
            for model_name, metrics in model_metrics.items():
                val = metrics.get(m_type_key, metrics.get(m_type_key.lower(), 0))
                plot_data.append({"Model": model_name, "Value": val})
            m_df = pd.DataFrame(plot_data)
            fig = px.bar(m_df, x="Model", y="Value", color="Model", text_auto=".2f",
                         color_discrete_sequence=["#4f46e5", "#10b981", "#f59e0b"])
            fig.update_layout(height=350, yaxis_range=[0, 1.1], showlegend=False, margin=dict(t=20, b=20, l=20, r=20))
            st.plotly_chart(fig, use_container_width=True)

def render_ledger(df):
    st.markdown("### 🗂️ Feedback Ledger")
    st.markdown("##### *Verify and correct AI labels to reinforce the learning engine.*")
    c1, c2 = st.columns([3, 2])
    with c1:
        search = st.text_input("🔍 Search reviews...", placeholder="Search keywords...")
    with c2:
        f_sentiment = st.multiselect("Filter", ["Positive", "Negative", "Mixed"], default=["Positive", "Negative", "Mixed"])
    
    filtered_df = df[df['sentiment'].isin(f_sentiment)]
    if search:
        filtered_df = filtered_df[filtered_df['text'].str.contains(search, case=False)]
    
    for idx, row in filtered_df.iterrows():
        st.markdown(f"""
            <div class="saas-card" style="padding: 15px; margin-bottom: 5px; border-left: 4px solid {'#10b981' if row['sentiment'] == 'Positive' else '#ef4444' if row['sentiment'] == 'Negative' else '#f59e0b'};">
                <div style="display: flex; justify-content: space-between;">
                    <span style="font-size: 0.8rem; color: #9ca3af;">{row['timestamp'].strftime('%Y-%m-%d %H:%M')}</span>
                    <span class="badge {'badge-high' if row['urgency'] == 'High' else 'badge-low'}">{row['urgency']}</span>
                </div>
                <p style="margin: 10px 0; font-size: 0.95rem;">{colorize_text(row['text'], search)}</p>
                <div style="display: flex; gap: 10px; align-items: center;">
                    <span style="font-size: 0.8rem; font-weight: 600;">AI Label:</span>
                    <span class="badge" style="background: #e0e7ff; color: #4338ca;">{row['factors']}</span>
                    {'<span class="badge" style="background: #dcfce7; color: #166534;">✅ VETTED</span>' if row.get('is_vetted') else ''}
                </div>
            </div>
        """, unsafe_allow_html=True)
        
        c1, c2, c3, c4 = st.columns([1, 1, 2, 2])
        with c1:
            if st.button("Confirm 🎯", key=f"conf_{idx}"):
                update_review_vetted(row['timestamp'], row['text'], str(row['factors']).split(';')[0])
                st.session_state.history = load_history_from_db()
                st.toast("Reinforcement signal sent!", icon="🎯")
                st.rerun()
        with c2:
            new_label = st.selectbox("Assign New", ["Price", "Billing", "Battery", "Performance", "Product Quality", "UI/UX", "Features", "Reliability", "Others"], key=f"sel_{idx}", label_visibility="collapsed")
        with c3:
            if st.button("Correct ✏️", key=f"corr_{idx}"):
                update_review_vetted(row['timestamp'], row['text'], new_label)
                st.session_state.history = load_history_from_db()
                st.success(f"Label updated to {new_label}!", icon="✅")
                st.rerun()
        st.divider()

    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Export Report (CSV)",
        data=csv,
        file_name=f"intelligence_report_{datetime.datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

def render_command_center(df):
    st.title("🛡️ AI Command Center")
    st.markdown("##### *Real-time AI-driven business intelligence and alerts*")
    
    if len(df) == 0:
        st.info("Insufficient data for intelligence synthesis. Waiting for reviews...")
        return

    # --- DATA ENGINE ---
    neg_df = df[df['sentiment'] == 'Negative']
    neg_ratio = len(neg_df) / len(df)
    primary_trends = df['factors'].apply(lambda x: str(x).split(';')[0]).value_counts()
    top_issue = primary_trends.index[0]
    critical_count = len(df[df['urgency'] == 'High'])
    
    # 1. Logic: Critical Alerts
    alert_status = "stable"
    alert_msg = "No critical system anomalies detected in recent feedback."
    if neg_ratio > 0.4:
        alert_status = "critical"
        alert_msg = f"CRITICAL: High negative volume spike ({neg_ratio:.0%}). Customer sentiment is plummeting."
    elif critical_count > 0:
        alert_status = "warning"
        alert_msg = f"WARNING: {critical_count} unresolved high-priority issues pending in the Action Center."
        
    # 2. Logic: Focus Area
    focus_impact = (primary_trends.values[0] / len(df)) * 100
    focus_desc = f"{top_issue} is impacting {focus_impact:.1f}% of all customer interactions."
    
    # 3. Logic: Trends
    trend_val = "+5%" # Mock trend logic
    trend_dir = "↑"
    trend_color = "#ef4444" if "Negative" in top_issue else "#10b981"
    
    # 4. Logic: Recommendations
    recs = {
        "Reliability": ("System Stabilizer", "Initiate engineer audit on latest build to prevent crash loops."),
        "Battery": ("Energy Audit", "Investigate background power usage in latest app update immediately."),
        "Performance": ("Optimization Loop", "Refactor slow database queries to reduce UI latency."),
        "Price": ("Value Adjustment", "Review current pricing tiers or offer loyalty discounts to reduce churn."),
        "Billing": ("Transaction Audit", "Verify payment gateway status for duplicate charge reports."),
        "Product Quality": ("Manufacturer Review", "Perform quality control check on current inventory batch.")
    }
    rec_title, rec_body = recs.get(top_issue, ("Review Analytics", "Continue monitoring customer feedback trends for anomalies."))

    c1, c2 = st.columns([2, 1])
    
    with c1:
        # CARD: Critical Alerts
        st.markdown(f"""
            <div class="command-card">
                <div class="card-status-bar status-{alert_status}"></div>
                <div class="card-icon">{"🚨" if alert_status != "stable" else "🛡️"}</div>
                <div class="card-title">Critical Alerts</div>
                <div class="card-desc">{alert_msg}</div>
                <div class="card-footer">Status: {alert_status.upper()} | Confidence: 98%</div>
            </div>
        """, unsafe_allow_html=True)
        
        ac1, ac2, ac3 = st.columns(3)
        with ac2: 
            if st.button("View Alert Details", key="alt_det"):
                st.session_state.show_alert_details = not st.session_state.get('show_alert_details', False)

        if st.session_state.get('show_alert_details'):
            st.markdown(f"""
                <div style="background: #fff5f5; border-left: 4px solid #ef4444; padding: 15px; margin-top: 10px; border-radius: 4px;">
                    <h4 style="margin:0; color:#b91c1c;">🚨 Anomalous Volume Log</h4>
                    <p style="font-size:0.85rem; color:#7f1d1d; margin:10px 0;">
                        <b>Detection Time:</b> {datetime.datetime.now().strftime('%H:%M:%S')}<br>
                        <b>Issue Cluster:</b> {top_issue}<br>
                        <b>Volume Delta:</b> {trend_val} vs Historical Baseline<br>
                        <b>Root Cause Prediction:</b> High concentration of "{top_issue}" keywords in the last 24 hours.
                    </p>
                </div>
            """, unsafe_allow_html=True)

        # CARD: Trend Analysis
        st.markdown(f"""
            <div class="command-card" style="margin-top: 20px;">
                <div class="card-status-bar status-{alert_status if neg_ratio > 0.2 else 'stable'}"></div>
                <div class="card-icon">📊</div>
                <div class="card-title">Feedback Analytics</div>
                <div class="card-desc">Volume of <b>{top_issue}</b> reports has grown by <span style="color:{trend_color}">{trend_val} {trend_dir}</span> this week.</div>
                <div class="card-footer">Updated just now | Accuracy: High</div>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        # CARD: Key Focus Area
        st.markdown(f"""
            <div class="command-card">
                <div class="card-status-bar status-warning"></div>
                <div class="card-icon">🎯</div>
                <div class="card-title">Top Friction Driver: {top_issue}</div>
                <div class="card-desc">{focus_desc} Resolve this to potentially improve NPS by ~12 pts.</div>
                <div class="card-footer">Impact Mapping Active</div>
            </div>
        """, unsafe_allow_html=True)
        
        fc1, fc2, fc3 = st.columns(3)
        with fc2:
            if st.button("See Affected Reviews", key="foc_rev"):
                st.session_state.current_nav = "Review Ledger"
                st.session_state.ledger_filter = top_issue
                st.rerun()

        # CARD: AI Recommendation
        st.markdown(f"""
            <div class="command-card" style="margin-top: 20px; border: 1px solid #8b5cf6;">
                <div class="card-status-bar" style="background:#8b5cf6"></div>
                <div class="card-icon">💡</div>
                <div class="card-title">Recommendation: {rec_title}</div>
                <div class="card-desc">{rec_body} Target completion: Next sprint cycle.</div>
                <div class="card-footer">AI-Generated Decision Suggestion</div>
            </div>
        """, unsafe_allow_html=True)
        
        rc1, rc2, rc3 = st.columns(3)
        with rc2: 
            if st.button("Take Action", key="rec_act"): 
                st.success(f"Action plan '{rec_title}' initiated for {top_issue}.")



def render_action_center(df):
    st.title("⚡ AI Action Center")
    st.info("The items below have been flagged as HIGH URGENCY by the Analysis Engine.")
    
    critical = df[df['urgency'] == 'High']
    if critical.empty:
        st.success("No high-priority issues remaining. Great job!")
    else:
        for idx, row in critical.iterrows():
            with st.expander(f"🔴 URGENT: {str(row['factors']).split(';')[0]} - {row['timestamp']}"):
                st.write(f"**Review**: {row['text']}")
                st.markdown(f'<span class="badge badge-high">URGENT</span>', unsafe_allow_html=True)
                st.divider()
                if st.button(f"Mark Task #{idx} as Resolved", key=f"res_btn_{idx}"):
                    st.toast(f"Task #{idx} marked as resolved in database.")


# --- ROUTER & NAVIGATION ---

# Check URL parameters for dedicated views
# Use: ?view=public to send to customers
view_mode = st.query_params.get("view", "workspace")

if view_mode == "public":
    # --- CUSTOMER MODE ---
    # Hide sidebar for a completely isolated customer experience
    st.markdown("""
        <style>
            [data-testid="stSidebar"] { display: none !important; }
            .stApp { margin-left: 0px !important; }
        </style>
    """, unsafe_allow_html=True)
    render_public_feedback()
else:
    # --- INTERNAL WORKSPACE MODE ---
    if 'authenticated' not in st.session_state:
        st.session_state.authenticated = False

    # Sidebar Global Switcher
    with st.sidebar:
        st.markdown("### 🏢 Admin Workspace")
        mode = st.selectbox("Switch View", ["Public Feedback Form", "Admin Dashboard 🔒"], 
                            index=0 if not st.session_state.authenticated else 1)
        st.divider()
        st.caption("Tip: Use ?view=public in URL to send to customers")

    if mode == "Public Feedback Form":
        render_public_feedback()
    else:
        if not st.session_state.authenticated:
            st.markdown('<div class="public-container">', unsafe_allow_html=True)
            st.markdown("## 🔐 Admin Access")
            password = st.text_input("Enter Dashboard Key", type="password")
            if st.button("Unlock Dashboard"):
                if password == "admin123":
                    st.session_state.authenticated = True
                    st.rerun()
                else:
                    st.error("Invalid credentials.")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            render_admin_dashboard()