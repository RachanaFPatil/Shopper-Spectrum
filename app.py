import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")

# All saved models live in the "models" folder next to this file
MODEL_DIR = Path(__file__).parent / "models"

# Colour, icon and business advice for each customer segment
SEGMENTS = {
    "High-Value": {"color": "#00B894", "icon": "💎",
                   "text": "Recent, frequent and big spenders. Reward and retain them (loyalty offers, early access)."},
    "Regular":    {"color": "#0984E3", "icon": "🛍️",
                   "text": "Steady buyers who are not yet premium. Encourage higher spend (bundles, upsell)."},
    "Occasional": {"color": "#F39C12", "icon": "🕒",
                   "text": "Buy rarely and spend little. Nudge them to return (reminders, small discounts)."},
    "At-Risk":    {"color": "#D63031", "icon": "⚠️",
                   "text": "Have not purchased for a long time. Win them back (re-engagement campaigns)."},
}

# ---------- Custom styling (CSS) ----------
st.markdown("""
<style>
    .block-container {padding-top: 2rem; max-width: 820px;}
    [data-testid="stSidebar"] {background: linear-gradient(180deg, #6C5CE7 0%, #8E7CF3 100%);}
    [data-testid="stSidebar"] * {color: #FFFFFF !important;}
    .hero {background: linear-gradient(135deg, #6C5CE7 0%, #A29BFE 100%); padding: 2.2rem 2rem;
           border-radius: 18px; color: white; margin-bottom: 1.5rem;
           box-shadow: 0 8px 24px rgba(108, 92, 231, 0.25);}
    .hero h1 {color: white; margin: 0; font-size: 2.3rem;}
    .hero p {color: #F1EFFF; margin: 0.4rem 0 0 0; font-size: 1.05rem;}
    .page-title {font-size: 1.9rem; font-weight: 700; color: #2D3436; margin-bottom: 0.2rem;}
    .page-sub {color: #636E72; margin-bottom: 1.2rem;}
    .feature {background: white; border-radius: 14px; padding: 1.2rem 1.3rem; height: 100%;
              box-shadow: 0 2px 12px rgba(0,0,0,0.06); border-top: 4px solid #6C5CE7;}
    .feature h3 {margin: 0 0 0.4rem 0; font-size: 1.15rem;}
    .feature p {margin: 0; color: #636E72; font-size: 0.95rem;}
    .seg-card {border-radius: 16px; padding: 1.5rem; color: white; margin-top: 1rem;
               box-shadow: 0 6px 18px rgba(0,0,0,0.15);}
    .seg-card .label {font-size: 0.9rem; opacity: 0.9; letter-spacing: 1px; text-transform: uppercase;}
    .seg-card .name {font-size: 2rem; font-weight: 800; margin: 0.2rem 0 0.5rem 0;}
    .seg-card .desc {font-size: 1rem; opacity: 0.95;}
    .rec-card {background: white; border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: 0.7rem;
               box-shadow: 0 2px 10px rgba(0,0,0,0.07); display: flex; align-items: center; gap: 1rem;}
    .rec-rank {background: #6C5CE7; color: white; font-weight: 700; border-radius: 50%;
               min-width: 38px; height: 38px; display: flex; align-items: center; justify-content: center;}
    .rec-body {flex: 1;}
    .rec-name {font-weight: 700; color: #2D3436; font-size: 1.02rem;}
    .bar-bg {background: #ECEBFB; border-radius: 8px; height: 8px; margin-top: 0.5rem;}
    .bar-fill {background: linear-gradient(90deg, #6C5CE7, #A29BFE); height: 8px; border-radius: 8px;}
    .rec-score {color: #636E72; font-size: 0.82rem; margin-top: 0.25rem;}
    div.stButton > button {background: linear-gradient(135deg, #6C5CE7, #8E7CF3); color: white; border: none;
                           border-radius: 10px; padding: 0.6rem 1.6rem; font-weight: 600;}
    div.stButton > button:hover {color: white; box-shadow: 0 4px 14px rgba(108, 92, 231, 0.4);}
</style>
""", unsafe_allow_html=True)


# ---------- Load saved models once (cached for speed) ----------
@st.cache_resource
def load_segmentation_model():
    scaler = joblib.load(MODEL_DIR / "rfm_scaler.pkl")
    kmeans = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    with open(MODEL_DIR / "cluster_labels.json") as f:
        label_map = {int(k): v for k, v in json.load(f).items()}
    return scaler, kmeans, label_map


@st.cache_resource
def load_recommender():
    similarity = np.load(MODEL_DIR / "product_similarity.npy")
    with open(MODEL_DIR / "product_names.json") as f:
        products = json.load(f)
    name_to_idx = {p: i for i, p in enumerate(products)}
    return similarity, products, name_to_idx


def recommend(product_name, n=5):
    """Return the n most similar products, or (None, hints) if the name is not found."""
    similarity, products, name_to_idx = load_recommender()
    name = str(product_name).strip().upper()
    if name not in name_to_idx:
        hints = [p for p in products if name and name in p][:5]
        return None, hints
    scores = similarity[name_to_idx[name]].copy()
    scores[name_to_idx[name]] = -1  # do not recommend the product itself
    top = np.argsort(scores)[::-1][:n]
    return [(products[i], float(scores[i])) for i in top], None


def predict_segment(recency, frequency, monetary):
    """Same steps as training: log1p -> scaler -> KMeans -> segment name."""
    scaler, kmeans, label_map = load_segmentation_model()
    row = pd.DataFrame([[recency, frequency, monetary]],
                       columns=["Recency", "Frequency", "Monetary"])
    cluster = int(kmeans.predict(scaler.transform(np.log1p(row)))[0])
    return label_map[cluster]


# ---------- Sidebar navigation ----------
st.sidebar.markdown("## 🛒 Shopper Spectrum")
page = st.sidebar.radio("Navigation", ["Home", "Clustering", "Recommendation"])

# ---------- Page 1: Home ----------
if page == "Home":
    st.markdown("""
    <div class="hero">
        <h1>🛒 Shopper Spectrum</h1>
        <p>Customer Segmentation and Product Recommendations in E-Commerce</p>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.markdown("""
    <div class="feature">
        <h3>👥 Customer Segmentation</h3>
        <p>Enter Recency, Frequency and Monetary values to find out whether a customer
        is High-Value, Regular, Occasional or At-Risk.</p>
    </div>
    """, unsafe_allow_html=True)
    c2.markdown("""
    <div class="feature">
        <h3>🎯 Product Recommendation</h3>
        <p>Enter a product name to get 5 similar products, based on what other customers
        bought together.</p>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.caption("👈 Use the sidebar to open a module.")

# ---------- Page 2: Customer Segmentation ----------
elif page == "Clustering":
    st.markdown('<div class="page-title">👥 Customer Segmentation</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Enter the customer\'s RFM values to predict the segment.</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = c2.number_input("Frequency (number of purchases)", min_value=1, value=3, step=1)
    monetary = c3.number_input("Monetary (total spend)", min_value=0.01, value=500.00,
                               step=10.0, format="%.2f")

    if st.button("Predict Cluster"):
        segment = predict_segment(recency, frequency, monetary)
        info = SEGMENTS.get(segment, {"color": "#636E72", "icon": "👤", "text": ""})
        st.markdown(f"""
        <div class="seg-card" style="background: {info['color']};">
            <div class="label">This customer belongs to</div>
            <div class="name">{info['icon']} {segment}</div>
            <div class="desc">{info['text']}</div>
        </div>
        """, unsafe_allow_html=True)

# ---------- Page 3: Product Recommendation ----------
else:
    st.markdown('<div class="page-title">🎯 Product Recommender</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Enter a product name to see 5 similar products.</div>',
                unsafe_allow_html=True)

    product = st.text_input("Enter Product Name", placeholder="e.g. GREEN VINTAGE SPOT BEAKER")

    if st.button("Get Recommendations"):
        if not product.strip():
            st.warning("Please enter a product name.")
        else:
            recs, hints = recommend(product)
            if recs is None:
                st.error("Product not found. Please check the spelling.")
                if hints:
                    st.write("Did you mean one of these?")
                    for h in hints:
                        st.markdown(f"- {h}")
            else:
                st.markdown("#### Recommended Products")
                top_score = max(recs[0][1], 1e-9)
                for i, (name, score) in enumerate(recs, start=1):
                    width = max(min(score / top_score * 100, 100), 3)
                    st.markdown(f"""
                    <div class="rec-card">
                        <div class="rec-rank">{i}</div>
                        <div class="rec-body">
                            <div class="rec-name">{name}</div>
                            <div class="bar-bg"><div class="bar-fill" style="width: {width:.0f}%;"></div></div>
                            <div class="rec-score">Similarity: {score:.2f}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
