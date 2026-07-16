import streamlit as st
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os
import gdown

st.set_page_config(
    page_title="Yoruba FinTech Translator",
    page_icon="🏦",
    layout="centered"
)

MODEL_PATH = "model"

def download_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs(MODEL_PATH)

    files = {
        "config.json":            "1aobQowY1mrqJ1xH1xju46Jvq6q5BF-f6",
        "generation_config.json": "16ARMrCkb3pSvdtTluaIzKchNxbLO9iQW",
        "tokenizer.json":         "1lF7ihV-mXCZLe_acC5XiutvgNHQma8lS",
        "tokenizer_config.json":  "1YM6kUPOT8Z7S1Y7a04fsLCtsn8YirQV1",
        "model.safetensors":      "1WtBlqBVRI12kCQ7gKJoTHoRySTHD5DRg",
    }

    for filename, file_id in files.items():
        filepath = os.path.join(MODEL_PATH, filename)
        if not os.path.exists(filepath):
            with st.spinner(f"Downloading {filename}..."):
                gdown.download(
                    f"https://drive.google.com/uc?id={file_id}",
                    filepath,
                    quiet=False
                )

download_model()

@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()
    return tokenizer, model, device

with st.spinner("Loading model, please wait..."):
    tokenizer, model, device = load_model()

def translate(text):
    tokenizer.src_lang = "eng_Latn"
    forced_bos_token_id = tokenizer.convert_tokens_to_ids("yor_Latn")
    inputs = tokenizer(
        text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    ).to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            forced_bos_token_id=forced_bos_token_id,
            max_length=128,
            num_beams=4,
        )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

st.title("🏦 Yoruba FinTech Translation System")
st.markdown("**Context-Aware English to Yoruba Machine Translation for Digital Banking**")
st.markdown("---")

category = st.selectbox(
    "Select Banking Context:",
    [
        "Authentication",
        "Balance Enquiry",
        "Transfer Instruction",
        "Transaction Alert",
        "Error Message",
        "Account Security",
        "Bank Charge Notification"
    ]
)

examples = {
    "Authentication":           ["Enter your PIN", "OTP verified successfully", "Login successful"],
    "Balance Enquiry":          ["Your account balance is", "Insufficient funds for this transaction", "Available balance"],
    "Transfer Instruction":     ["Transfer successful", "Enter beneficiary account number", "Daily transfer limit"],
    "Transaction Alert":        ["Your account has been credited", "Your account has been debited", "Transaction is pending"],
    "Error Message":            ["Insufficient balance", "Network error occurred", "Please try again later"],
    "Account Security":         ["Your account has been blocked", "Suspicious activity detected", "Do not share your PIN with anyone"],
    "Bank Charge Notification": ["Monthly maintenance fee deducted", "No charge for this transaction", "Transfer fee deducted"],
}

st.markdown("**Quick Examples:**")
cols = st.columns(3)
selected_example = ""
for i, example in enumerate(examples[category]):
    if cols[i].button(example, use_container_width=True):
        selected_example = example

st.markdown("**Enter English Banking Text:**")
input_text = st.text_area(
    "",
    value=selected_example,
    height=100,
    placeholder="Type English banking text here..."
)

if st.button("Translate to Yoruba 🔁", use_container_width=True, type="primary"):
    if input_text.strip():
        with st.spinner("Translating..."):
            yoruba = translate(input_text)
        st.markdown("---")
        st.markdown("**Translation Result:**")
        col1, col2 = st.columns(2)
        with col1:
            st.info(f"🇬🇧 **English**\n\n{input_text}")
        with col2:
            st.success(f"🇳🇬 **Yoruba**\n\n{yoruba}")
        st.markdown("---")
        st.caption(f"Context: {category} | Model: NLLB-200 Fine-tuned on FinTech Corpus")
    else:
        st.warning("Please enter some text to translate.")

with st.expander("📊 Model Evaluation Results"):
    st.markdown("**Automatic Metrics (Test Set - 46 pairs)**")
    col1, col2, col3 = st.columns(3)
    col1.metric("BLEU Score", "54.58")
    col2.metric("ROUGE-L", "0.8269")
    col3.metric("METEOR", "0.7558")
    st.markdown("**Human Validation Results (14 sentences)**")
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Financial Accuracy", "4.29/5")
    col2.metric("Tonal Correctness", "4.57/5")
    col3.metric("Contextual Meaning", "4.50/5")
    col4.metric("Fluency", "4.93/5")
    col5.metric("Safety", "4.93/5")
    st.success("Overall Human Validation Score: 92.9%")

st.markdown("---")
st.caption("Final Year Project | Context-Aware MNMT for Yoruba Digital Banking | KWASU")