import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import matplotlib.pyplot as plt
import numpy as np

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis — BERT",
    page_icon="🎬",
    layout="wide"
)

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = './bert_sentiment_final'
    tokenizer  = BertTokenizer.from_pretrained(model_path)
    model      = BertForSequenceClassification.from_pretrained(
        model_path, output_attentions=True
    )
    model.eval()
    return tokenizer, model

tokenizer, model = load_model()
device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model   = model.to(device)
MAX_LEN = 128

# ── Predict function ──────────────────────────────────────────────────────────
def predict(text):
    enc = tokenizer(
        text, return_tensors='pt',
        max_length=MAX_LEN, truncation=True, padding='max_length'
    ).to(device)
    with torch.no_grad():
        output = model(**enc)
    probs      = torch.softmax(output.logits, dim=1)[0]
    pred_label = output.logits.argmax().item()
    # Attention weights from last layer, first head, CLS token
    attn       = output.attentions[-1][0, 0, 0, :].cpu().numpy()
    real_len   = enc['attention_mask'][0].sum().item()
    tokens     = tokenizer.convert_ids_to_tokens(enc['input_ids'][0])[:real_len]
    attn       = attn[:real_len]
    return {
        'label'         : 'Positive' if pred_label == 1 else 'Negative',
        'confidence'    : round(probs[pred_label].item() * 100, 2),
        'positive_prob' : round(probs[1].item() * 100, 2),
        'negative_prob' : round(probs[0].item() * 100, 2),
        'tokens'        : tokens,
        'attention'     : attn
    }

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("🎬 Sentiment Analysis with BERT")
st.caption("Fine-tuned bert-base-uncased on IMDB Movie Reviews")
st.divider()

col1, col2 = st.columns([1.2, 1], gap="large")

with col1:
    st.subheader("Input")
    text_input = st.text_area(
        label="Enter a movie review",
        placeholder="Type or paste a movie review here...",
        height=180,
        label_visibility="collapsed"
    )
    analyse_btn = st.button("Analyse Sentiment", type="primary", use_container_width=True)

    st.divider()
    st.subheader("Try an example")
    examples = [
        "This movie was absolutely brilliant!",
        "Terrible film, complete waste of time.",
        "One of the best performances I have ever seen.",
        "The plot was boring and predictable.",
        "An outstanding masterpiece of cinema.",
    ]
    for ex in examples:
        if st.button(ex[:45], use_container_width=True, key=ex):
            text_input = ex
            analyse_btn = True

with col2:
    st.subheader("Result")
    if analyse_btn and text_input.strip():
        with st.spinner("Analysing..."):
            result = predict(text_input)

        # Sentiment label with colour
        if result['label'] == 'Positive':
            st.success(f"Positive  —  {result['confidence']}% confident")
        else:
            st.error(f"Negative  —  {result['confidence']}% confident")

        # Probability bars
        st.markdown("**Probability breakdown:**")
        st.progress(result['positive_prob'] / 100,
                    text=f"Positive: {result['positive_prob']}%")
        st.progress(result['negative_prob'] / 100,
                    text=f"Negative: {result['negative_prob']}%")

        st.divider()

        # Attention weights chart
        st.markdown("**Attention weights** (which tokens BERT focused on):")
        fig, ax = plt.subplots(figsize=(9, 2.5))
        tokens  = result['tokens']
        attn    = result['attention']
        colors  = ['#6366f1' if a > np.mean(attn) else '#e0e7ff' for a in attn]
        ax.bar(range(len(tokens)), attn, color=colors, edgecolor='white')
        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(tokens, rotation=45, ha='right', fontsize=8)
        ax.set_ylabel('Attention', fontsize=9)
        ax.set_title('BERT Attention — [CLS] to each token', fontsize=10)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    elif analyse_btn and not text_input.strip():
        st.warning("Please enter some text first.")
    else:
        st.info("Enter a review and click Analyse Sentiment.")

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Model: bert-base-uncased · Fine-tuned on IMDB · Framework: Hugging Face Transformers")
