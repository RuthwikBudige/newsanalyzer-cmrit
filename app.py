"""
Streamlit Web Interface for News Sentiment Analyzer
A modern, visually appealing dashboard for analyzing news sentiment.
"""

import os
import json
import streamlit as st
import pandas as pd
from predict import predict_sentiment, load_model

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
METRICS_PATH = os.path.join(BASE_DIR, 'model', 'metrics.json')
DATASET_PATH = os.path.join(BASE_DIR, 'dataset.csv')


# ──────────────────────────────────────────────────────────────
# Page Configuration
# ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="News Sentiment Analyzer",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header */
    .main-header {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        text-align: center;
        box-shadow: 0 10px 40px rgba(0,0,0,0.3);
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.5rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        color: #a5b4fc;
        font-size: 1.1rem;
        margin-top: 0.5rem;
        font-weight: 300;
    }

    /* Result Cards */
    .sentiment-card {
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        margin: 1rem 0;
        box-shadow: 0 8px 32px rgba(0,0,0,0.15);
        backdrop-filter: blur(10px);
    }
    .sentiment-positive {
        background: linear-gradient(135deg, #065f46, #047857, #059669);
        border: 1px solid #34d399;
    }
    .sentiment-negative {
        background: linear-gradient(135deg, #7f1d1d, #991b1b, #b91c1c);
        border: 1px solid #f87171;
    }
    .sentiment-neutral {
        background: linear-gradient(135deg, #78350f, #92400e, #b45309);
        border: 1px solid #fbbf24;
    }
    .sentiment-label {
        font-size: 2rem;
        font-weight: 700;
        color: white;
        margin: 0.5rem 0;
    }
    .sentiment-emoji {
        font-size: 3.5rem;
    }
    .confidence-text {
        color: rgba(255,255,255,0.85);
        font-size: 1.1rem;
        font-weight: 400;
    }

    /* Metric Cards */
    .metric-card {
        background: linear-gradient(135deg, #1e1b4b, #312e81);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        border: 1px solid rgba(129, 140, 248, 0.2);
        box-shadow: 0 4px 16px rgba(0,0,0,0.15);
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #a5b4fc;
    }
    .metric-label {
        font-size: 0.85rem;
        color: rgba(255,255,255,0.6);
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-top: 0.3rem;
    }

    /* Probability bars */
    .prob-container {
        background: rgba(255,255,255,0.05);
        border-radius: 12px;
        padding: 1.5rem;
        margin-top: 1rem;
        border: 1px solid rgba(255,255,255,0.1);
    }
    .prob-label {
        display: flex;
        justify-content: space-between;
        margin-bottom: 4px;
        color: rgba(255,255,255,0.8);
        font-size: 0.9rem;
    }
    .prob-bar-bg {
        background: rgba(255,255,255,0.1);
        border-radius: 20px;
        height: 12px;
        margin-bottom: 12px;
        overflow: hidden;
    }
    .prob-bar-fill-positive {
        background: linear-gradient(90deg, #059669, #34d399);
        height: 100%;
        border-radius: 20px;
        transition: width 0.5s ease;
    }
    .prob-bar-fill-negative {
        background: linear-gradient(90deg, #dc2626, #f87171);
        height: 100%;
        border-radius: 20px;
        transition: width 0.5s ease;
    }
    .prob-bar-fill-neutral {
        background: linear-gradient(90deg, #d97706, #fbbf24);
        height: 100%;
        border-radius: 20px;
        transition: width 0.5s ease;
    }

    /* Sample buttons */
    .sample-section {
        background: rgba(255,255,255,0.03);
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid rgba(255,255,255,0.08);
    }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29, #1a1744);
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #a5b4fc !important;
    }

    /* Hide streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Load Model & Metrics
# ──────────────────────────────────────────────────────────────
@st.cache_resource
def get_model():
    """Load model and vectorizer (cached)."""
    return load_model()


def load_metrics():
    """Load saved model metrics."""
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, 'r') as f:
            return json.load(f)
    return None


# ──────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📰 News Sentiment Analyzer</h1>
    <p>Powered by NLP &amp; Machine Learning — Analyze the emotional tone of any news text</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────
# Sidebar: Model Metrics & Info
# ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🧠 Model Information")
    st.markdown("---")
    
    st.markdown("**Algorithm:** Multinomial Naive Bayes")
    st.markdown("**Features:** TF-IDF Vectorization")
    st.markdown("**Categories:** Positive, Negative, Neutral")
    
    st.markdown("---")
    st.markdown("## 📊 Model Performance")
    
    metrics = load_metrics()
    if metrics:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['accuracy'] * 100:.1f}%</div>
                <div class="metric-label">Accuracy</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['precision'] * 100:.1f}%</div>
                <div class="metric-label">Precision</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        
        col3, col4 = st.columns(2)
        with col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['recall'] * 100:.1f}%</div>
                <div class="metric-label">Recall</div>
            </div>
            """, unsafe_allow_html=True)
        with col4:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{metrics['f1_score'] * 100:.1f}%</div>
                <div class="metric-label">F1 Score</div>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown(f"**Training Samples:** {metrics.get('train_samples', 'N/A')}")
        st.markdown(f"**Test Samples:** {metrics.get('test_samples', 'N/A')}")
    else:
        st.warning("⚠️ No metrics available. Train the model first.")
    
    st.markdown("---")
    st.markdown("## 📁 Dataset Stats")
    
    if os.path.exists(DATASET_PATH):
        df = pd.read_csv(DATASET_PATH)
        st.markdown(f"**Total Samples:** {len(df)}")
        st.markdown("**Sentiment Distribution:**")
        for sentiment, count in df['sentiment'].value_counts().items():
            emoji = {'Positive': '🟢', 'Negative': '🔴', 'Neutral': '🟡'}.get(sentiment, '⚪')
            st.markdown(f"  {emoji} {sentiment}: **{count}**")
        
        st.markdown("---")
        st.markdown("## 🏷️ Domains Covered")
        st.markdown("Politics • Technology • Business")
        st.markdown("Health • Sports • Entertainment")
    
    st.markdown("---")
    st.markdown(
        "<div style='text-align:center; color:rgba(255,255,255,0.3); font-size:0.8rem;'>"
        "Built with Streamlit & scikit-learn</div>",
        unsafe_allow_html=True
    )


# ──────────────────────────────────────────────────────────────
# Main Content: Input & Prediction
# ──────────────────────────────────────────────────────────────
try:
    model, vectorizer = get_model()
    model_loaded = True
except FileNotFoundError:
    model_loaded = False
    st.error(
        "⚠️ **Model not found!** Please train the model first by running:\n\n"
        "```bash\npython train_model.py\n```"
    )

if model_loaded:
    # Input Section
    col_input, col_result = st.columns([1.2, 0.8])
    
    with col_input:
        st.markdown("### ✍️ Enter News Text")
        user_input = st.text_area(
            "Paste a news headline or article below:",
            height=150,
            placeholder="e.g., 'Tech stocks soar as AI companies report record earnings...'"
        )
        
        analyze_btn = st.button("🔍 Analyze Sentiment", use_container_width=True, type="primary")
        
        # Sample Headlines
        st.markdown("### 💡 Quick Examples")
        sample_headlines = {
            "🟢 Positive": "Scientists announce breakthrough in renewable energy technology that could power millions of homes sustainably",
            "🔴 Negative": "Devastating earthquake hits major city causing widespread destruction and leaving thousands homeless",
            "🟡 Neutral": "Parliament to reconvene next week for scheduled budget discussion and policy review session"
        }
        
        sample_cols = st.columns(3)
        for idx, (label, headline) in enumerate(sample_headlines.items()):
            with sample_cols[idx]:
                if st.button(label, use_container_width=True, key=f"sample_{idx}"):
                    st.session_state['sample_text'] = headline
                    st.rerun()
    
    # Check if sample was clicked
    if 'sample_text' in st.session_state:
        user_input = st.session_state.pop('sample_text')
        analyze_btn = True
    
    # Prediction Result
    with col_result:
        if analyze_btn and user_input.strip():
            result = predict_sentiment(user_input, model, vectorizer)
            
            # Sentiment card
            sentiment = result['sentiment']
            confidence = result['confidence']
            emoji_map = {'Positive': '😊', 'Negative': '😟', 'Neutral': '😐'}
            css_class = f"sentiment-{sentiment.lower()}"
            
            st.markdown(f"""
            <div class="sentiment-card {css_class}">
                <div class="sentiment-emoji">{emoji_map.get(sentiment, '❓')}</div>
                <div class="sentiment-label">{sentiment}</div>
                <div class="confidence-text">Confidence: {confidence * 100:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Probability breakdown
            st.markdown("#### 📊 Probability Breakdown")
            probs = result['probabilities']
            
            for cls in ['Positive', 'Negative', 'Neutral']:
                prob = probs.get(cls, 0)
                emoji = '🟢' if cls == 'Positive' else '🔴' if cls == 'Negative' else '🟡'
                st.markdown(f"{emoji} **{cls}** — {prob * 100:.1f}%")
                st.progress(prob)
        
        elif analyze_btn:
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            st.markdown("""
            <div style="text-align:center; padding:3rem 1rem; color:rgba(255,255,255,0.4);">
                <div style="font-size:4rem; margin-bottom:1rem;">📰</div>
                <div style="font-size:1.1rem;">Enter a news headline or article<br>and click <b>Analyze Sentiment</b></div>
            </div>
            """, unsafe_allow_html=True)

    # ──────────────────────────────────────────────────────────────
    # Footer: Batch Analysis
    # ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📋 Batch Analysis")
    st.markdown("Analyze multiple headlines at once — enter one per line.")
    
    batch_input = st.text_area(
        "Enter multiple headlines (one per line):",
        height=120,
        placeholder="Stock markets surge after recovery announcement\nEarthquake hits coastal region\nParliament to reconvene on Monday",
        key="batch_input"
    )
    
    if st.button("🚀 Analyze All", use_container_width=True):
        lines = [line.strip() for line in batch_input.strip().split('\n') if line.strip()]
        if lines:
            results = []
            for line in lines:
                res = predict_sentiment(line, model, vectorizer)
                emoji = {'Positive': '🟢', 'Negative': '🔴', 'Neutral': '🟡'}.get(res['sentiment'], '⚪')
                results.append({
                    'Headline': line[:80] + ('...' if len(line) > 80 else ''),
                    'Sentiment': f"{emoji} {res['sentiment']}",
                    'Confidence': f"{res['confidence'] * 100:.1f}%"
                })
            
            results_df = pd.DataFrame(results)
            st.dataframe(results_df, use_container_width=True, hide_index=True)
        else:
            st.warning("⚠️ Please enter at least one headline.")

    # ──────────────────────────────────────────────────────────────
    # Upload Dataset & Predict Sentiments
    # ──────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📤 Upload Dataset & Predict Sentiments")
    st.markdown(
        "Upload a CSV file with news titles or articles. The model will **predict the sentiment** "
        "(Positive / Negative / Neutral) for every row automatically.  \n"
        "Your CSV should have a text column such as `title`, `headline`, `text`, or `description`."
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload a CSV with a text column — the model will predict sentiment for each row"
    )

    if uploaded_file is not None:
        try:
            new_df = pd.read_csv(uploaded_file)
            st.success(f"✅ File loaded: **{uploaded_file.name}** — {len(new_df)} records")

            # Auto-detect the text column
            text_col_candidates = ['title', 'headline', 'text', 'news', 'article', 'description', 'content', 'summary']
            detected_col = None
            for col_name in text_col_candidates:
                for actual_col in new_df.columns:
                    if col_name.lower() == actual_col.lower().strip():
                        detected_col = actual_col
                        break
                if detected_col:
                    break

            # Let user pick or confirm the column
            all_columns = list(new_df.columns)
            default_idx = all_columns.index(detected_col) if detected_col else 0

            selected_col = st.selectbox(
                "📌 Select the column containing news text:",
                options=all_columns,
                index=default_idx,
                help="Choose which column has the news titles or articles to analyze"
            )

            # Show data preview
            st.markdown("**📋 Data Preview (first 5 rows):**")
            st.dataframe(new_df.head(), use_container_width=True, hide_index=True)

            # Predict button
            if st.button("🔍 Predict Sentiments for All Rows", use_container_width=True, type="primary"):
                with st.spinner(f"⏳ Analyzing {len(new_df)} rows... Please wait."):
                    sentiments = []
                    confidences = []
                    prob_pos_list = []
                    prob_neg_list = []
                    prob_neu_list = []

                    progress_bar = st.progress(0)
                    for idx, row in new_df.iterrows():
                        text = str(row[selected_col]) if pd.notna(row[selected_col]) else ""
                        if text.strip():
                            result = predict_sentiment(text, model, vectorizer)
                            sentiments.append(result['sentiment'])
                            confidences.append(round(result['confidence'] * 100, 1))
                            prob_pos_list.append(round(result['probabilities'].get('Positive', 0) * 100, 1))
                            prob_neg_list.append(round(result['probabilities'].get('Negative', 0) * 100, 1))
                            prob_neu_list.append(round(result['probabilities'].get('Neutral', 0) * 100, 1))
                        else:
                            sentiments.append("N/A")
                            confidences.append(0)
                            prob_pos_list.append(0)
                            prob_neg_list.append(0)
                            prob_neu_list.append(0)
                        progress_bar.progress((idx + 1) / len(new_df))

                    # Add results to dataframe
                    results_df = new_df.copy()
                    results_df['Predicted_Sentiment'] = sentiments
                    results_df['Confidence_%'] = confidences
                    results_df['Positive_%'] = prob_pos_list
                    results_df['Negative_%'] = prob_neg_list
                    results_df['Neutral_%'] = prob_neu_list

                st.success(f"🎉 **Done!** Predicted sentiments for {len(new_df)} rows.")
                st.balloons()

                # Summary stats
                st.markdown("#### 📊 Sentiment Distribution Summary")
                summary_cols = st.columns(3)
                sentiment_counts = pd.Series(sentiments).value_counts()

                for idx, (label, emoji, color) in enumerate([
                    ('Positive', '🟢', '#059669'),
                    ('Negative', '🔴', '#dc2626'),
                    ('Neutral', '🟡', '#d97706')
                ]):
                    count = sentiment_counts.get(label, 0)
                    pct = (count / len(sentiments) * 100) if sentiments else 0
                    with summary_cols[idx]:
                        st.markdown(f"""
                        <div class="metric-card">
                            <div class="sentiment-emoji" style="font-size:2rem;">{emoji}</div>
                            <div class="metric-value">{count}</div>
                            <div class="metric-label">{label} ({pct:.0f}%)</div>
                        </div>
                        """, unsafe_allow_html=True)

                # Results table
                st.markdown("#### 📋 Full Prediction Results")
                st.dataframe(results_df, use_container_width=True, hide_index=True)

                # Download button
                csv_output = results_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Results as CSV",
                    data=csv_output,
                    file_name="sentiment_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

        except Exception as e:
            st.error(f"❌ Could not process the file: {str(e)}")

