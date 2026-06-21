import streamlit as st
import numpy as np
import json
import os
from PIL import Image

# 1. Page Configuration
st.set_page_config(page_title="🦋 Butterfly Classifier AI", page_icon="🦋", layout="wide")

# 2. Advanced Custom Glassmorphism UI Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');

/* Global Font Override */
html, body, [class*="css"], .stMarkdown {
    font-family: 'Plus Jakarta Sans', sans-serif;
}

/* Background gradient */
.main {
    background: radial-gradient(circle at top right, #1e1b4b, #0f172a);
}

/* Sidebar adjustments */
[data-testid="stSidebar"] {
    background-color: rgba(15, 23, 42, 0.8);
}

/* Premium Title Section */
.hero {
    text-align: center;
    padding: 1.5rem 0 2.5rem 0;
}
.hero-title {
    font-size: 3.5rem;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(135deg, #4ade80 0%, #22d3ee 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}
.hero-sub {
    color: #94a3b8;
    font-size: 1.1rem;
    font-weight: 400;
}

/* Dynamic Glass Containers */
.glass-card {
    background: rgba(255, 255, 255, 0.03);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 24px;
    padding: 2rem;
    margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.37);
}

.result-card {
    background: linear-gradient(135deg, rgba(34, 197, 94, 0.1) 0%, rgba(6, 182, 212, 0.1) 100%);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(74, 222, 128, 0.25);
    border-radius: 24px;
    padding: 2rem;
    text-align: center;
    margin-bottom: 2rem;
}

.species {
    font-size: 2.5rem;
    font-weight: 800;
    color: #4ade80;
    letter-spacing: -0.5px;
    text-shadow: 0 0 20px rgba(74, 222, 128, 0.2);
}

.conf-label {
    color: #e2e8f0;
    font-size: 1.2rem;
    font-weight: 500;
    margin-top: 5px;
}

/* Custom Top 5 Predictions Chart styling */
.top5-container {
    background: rgba(15, 23, 42, 0.4);
    border-radius: 18px;
    padding: 1.5rem;
    border: 1px solid rgba(255, 255, 255, 0.05);
}
.top5-row {
    display: flex;
    align-items: center;
    gap: 15px;
    margin: 14px 0;
}
.rank {
    font-weight: 700;
    color: #64748b;
    width: 25px;
}
.label-text {
    flex: 2;
    color: #f1f5f9;
    font-weight: 500;
}
.bar-wrap {
    flex: 3;
    height: 10px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #22c55e, #06b6d4);
    border-radius: 999px;
}
.pct {
    width: 65px;
    text-align: right;
    font-weight: 600;
    color: #22d3ee;
}

/* Streamlit Button Customization */
.stButton>button {
    width: 100%;
    background: linear-gradient(135deg, #22c55e 0%, #06b6d4 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 16px !important;
    height: 54px !important;
    font-size: 18px !important;
    font-weight: 600 !important;
    letter-spacing: 0.5px;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 15px rgba(34, 197, 94, 0.2);
}
.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(6, 182, 212, 0.4);
}

/* Image rounding */
[data-testid="stImage"] img {
    border-radius: 20px;
    border: 1px solid rgba(255, 255, 255, 0.1);
}
</style>
""", unsafe_allow_html=True)

# 3. Model Loading Logic (Cached)
@st.cache_resource(show_spinner="Preparing AI Intelligence...")
def load_model():
    import onnxruntime as ort
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(BASE_DIR, "butterfly_model.onnx")
    names_path = os.path.join(BASE_DIR, "class_names.json")

    if not os.path.exists(model_path):
        return None, None, None, f"❌ Model not found: {model_path}"
    if not os.path.exists(names_path):
        return None, None, None, f"❌ Class file not found: {names_path}"

    try:
        session = ort.InferenceSession(model_path)
        input_name = session.get_inputs()[0].name
        with open(names_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        class_names = {str(k): v for k, v in raw.items()}
        return session, input_name, class_names, None
    except Exception as e:
        return None, None, None, f"❌ Error: {e}"

session, input_name, class_names, load_error = load_model()

# 4. Sidebar System Stats
with st.sidebar:
    st.markdown("### ⚙️ System Status")
    if load_error:
        st.error(load_error)
        st.info("📂 Make sure files are in the root directory.")
        st.stop()
    else:
        st.success("🧠 ONNX Model Loaded")
        st.metric(label="Total Supported Species", value=f"{len(class_names)} Classes")
    
    st.divider()
    st.markdown("""
    **How to use:**
    1. Upload a clear butterfly photo.
    2. Click the analyze button.
    3. The AI will provide top predictions with confidence scores.
    """)

# 5. Hero Header Section
st.markdown("""
<div class="hero">
    <div class="hero-title">🦋 Butterfly Vision AI</div>
    <div class="hero-sub">Next-generation Deep Learning classifier for global butterfly species identification</div>
</div>
""", unsafe_allow_html=True)

# 6. Main Dynamic Layout Split
main_col1, main_col2 = st.columns([1.1, 1], gap="large")

with main_col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📤 Image Repository")
    uploaded = st.file_uploader("Drop your butterfly image here", type=["jpg", "jpeg", "png", "webp"], label_visibility="collapsed")
    st.markdown('</div>', unsafe_allow_html=True)

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        fmt = img.format or uploaded.name.rsplit(".", 1)[-1].upper()
        
        st.markdown('<div class="glass-card" style="text-align:center;">', unsafe_allow_html=True)
        st.image(img, use_container_width=True)
        st.caption(f"📋 {uploaded.name} • {img.size[0]}×{img.size[1]} px • {fmt}")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        # Placeholder when no image is uploaded
        st.markdown("""
        <div class="glass-card" style="text-align:center; padding: 4rem 2rem; color: #64748b; border: 2px dashed rgba(255,255,255,0.1);">
            <p style="font-size: 3.5rem; margin-bottom:10px;">📸</p>
            <p style="font-size: 1.1rem;">Waiting for an image upload to activate analysis module...</p>
        </div>
        """, unsafe_allow_html=True)

with main_col2:
    if uploaded:
        st.markdown('<div class="glass-card" style="height: 100%;">', unsafe_allow_html=True)
        st.markdown("### ⚡ AI Diagnostics")
        
        # Action button triggered layout
        if st.button("🔍 Identify Species", use_container_width=True, type="primary"):
            with st.spinner("Decoding visual features..."):
                img_resized = img.resize((150, 150))
                arr = np.array(img_resized, dtype=np.float32) / 255.0
                arr = np.expand_dims(arr, axis=0)

                preds = session.run(None, {input_name: arr})[0][0]
                top5  = np.argsort(preds)[::-1][:5]
                best_label = class_names.get(str(top5[0]), f"Class {top5[0]}")
                best_conf  = round(float(preds[top5[0]]) * 100, 1)

            # Top Prediction Highlight Card
            st.markdown(f"""
            <div class="result-card">
                <div style="text-transform: uppercase; font-size: 0.85rem; letter-spacing: 2px; color: #22d3ee; font-weight: 700; margin-bottom: 5px;">Primary Match</div>
                <div class="species">{best_label.title()}</div>
                <div class="conf-label">Confidence Accuracy: {best_conf}%</div>
            </div>
            """, unsafe_allow_html=True)

            # Distribution Breakdown Chart
            st.markdown("#### 📊 Confidence Distribution (Top 5)")
            rows_html = '<div class="top5-container">'
            for rank_idx, idx in enumerate(top5):
                label = class_names.get(str(idx), f"Class {idx}").title()
                conf  = round(float(preds[idx]) * 100, 1)
                rows_html += f"""
                <div class="top5-row">
                    <span class="rank">#{rank_idx+1}</span>
                    <span class="label-text">{label}</span>
                    <div class="bar-wrap"><div class="bar-fill" style="width:{conf}%"></div></div>
                    <span class="pct">{conf}%</span>
                </div>"""
            rows_html += '</div>'
            st.markdown(rows_html, unsafe_allow_html=True)
            
        else:
            st.info("👆 Click the **Identify Species** button above to trigger neural inference.")
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="glass-card" style="color: #64748b;">
            <h4>ℹ️ Analysis Status</h4>
            <p>Please insert a valid dataset image in the repository workspace to populate the prediction breakdown matrix.</p>
        </div>
        """, unsafe_allow_html=True)

# 7. Sleek Footer
st.markdown("""
<div style='text-align:center; margin-top: 4rem; padding-top: 2rem; border-top: 1px solid rgba(255,255,255,0.05); color:#64748b; font-size:0.9rem;'>
    🦋 <b>Butterfly Vision Core v2.0</b> • Powered by Advanced CNN + ONNX Runtime Engine
</div>
""", unsafe_allow_html=True)