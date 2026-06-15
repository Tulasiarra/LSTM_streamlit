import streamlit as st
import os
import pandas as pd
from src.inference import analyze_text_sentiment

# Page Design Setup
st.set_page_config(page_title="NLP Classification Core", page_icon="📝", layout="wide")

# Modern Layout Styling
st.markdown("""
    <style>
    div[data-testid="stMetricValue"] { font-size: 2.2rem; font-weight: 700; color: #1e3a8a; }
    .stTextArea textarea { font-size: 1.1rem; }
    </style>
    """, unsafe_allow_html=True)

st.sidebar.header("⚙️ Core Hyperparameters")
st.sidebar.markdown("---")
st.sidebar.text_input("Recurrent Architecture", value="Long Short-Term Memory (LSTM)", disabled=True)
st.sidebar.text_input("Gating Operations", value="Forget, Input, Output Gates Active", disabled=True)
st.sidebar.info("The Cell State vector acts as a highway to run gradients unchanged down long time paths.")

st.title("📝 Enterprise Sentiment Analysis Engine — LSTM")
st.write("Deploys a gated recurrent neural structure built to isolate contextual sentiment vectors from sequential text.")
st.markdown("---")

col_left, col_right = st.columns([1.2, 1], gap="large")

with col_left:
    st.subheader("📥 Text Ingestion Interface")
    st.markdown("Input a text string below to pass through the tokenization matrix:")
    
    user_input = st.text_area(
        "Enter product review text:", 
        value="This module is excellent, robust, and highly efficient.",
        height=140
    )
    
    execute_nlp = st.button("EXECUTE NEURAL EVALUATION", type="primary", use_container_width=True)

with col_right:
    st.subheader("📊 Gated State Classification Analytics")
    
    if execute_nlp:
        if user_input.strip() == "":
            st.warning("Ingestion failure: Please input text characters first.")
        else:
            with st.spinner("Processing text arrays through hidden gate states..."):
                prob_score = analyze_text_sentiment(user_input)
                
            if prob_score is None:
                st.error("🚨 System Halt: Weights missing. Please run 'python src/training.py' in the command prompt.")
            else:
                m1, m2 = st.columns(2)
                sentiment_label = "POSITIVE OPERATIONAL TONE" if prob_score >= 0.5 else "NEGATIVE OPERATIONAL TONE"
                confidence_pct = prob_score if prob_score >= 0.5 else (1.0 - prob_score)
                
                with m1:
                    st.metric(label="Calculated Sequence Sentiment", value=sentiment_label)
                with m2:
                    st.metric(label="Sigmoid Probability Confidence", value=f"{confidence_pct:.2%}")
                
                # Visual confidence bar
                st.progress(prob_score, text=f"Sigmoid Distribution Index Vector: {prob_score:.4f}")
                
                # Quick explanation for professors
                st.markdown("""
                ### 🧠 Mathematical Architecture Insight
                Unlike a standard RNN which merely overwrites its hidden memory every step, this **LSTM** processes 
                your input text using three gating matrices:
                * **Forget Gate:** Drops irrelevant context words.
                * **Input Gate:** Writes newly discovered contextual vectors into the Cell State memory.
                * **Output Gate:** Determines the next Hidden State step based on the stabilized Cell State.
                """)
    else:
        st.info("System Standby. Input structural sequences to trace text evaluation trends.")