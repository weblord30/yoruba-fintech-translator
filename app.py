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

FILES = {
    "config.json":            "1aobQowY1mrqJ1xH1xju46Jvq6q5BF-f6",
    "generation_config.json": "16ARMrCkb3pSvdtTluaIzKchNxbLO9iQW",
    "tokenizer.json":         "1lF7ihV-mXCZLe_acC5XiutvgNHQma8lS",
    "tokenizer_config.json":  "1YM6kUPOT8Z7S1Y7a04fsLCtsn8YirQV1",
    "model.safetensors":      "1WtBlqBVRI12kCQ7gKJoTHoRySTHD5DRg",
}

def download_model():
    os.makedirs(MODEL_PATH, exist_ok=True)
    for filename, file_id in FILES.items():
        filepath = os.path.join(MODEL_PATH, filename)
        if not os.path.exists(filepath) or os.path.getsize(filepath) < 100:
            st.info(f"Downloading {filename}...")
            gdown.download(
                id=file_id,
                output=filepath,
                quiet=False,
                fuzzy=True
            )
            st.info(f"{filename} downloaded!")

@st.cache_resource
def load_model():
    download_model()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True
    )
    device = torch.device("cpu")
    model = model.to(device)
    model.eval()
    return tokenizer, model, device

with st.spinner("Setting up model, this may take a few minutes on first load..."):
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
    "Authentication": ["Enter your PIN", "OTP verified successfully", "Login successful"],
    "Balance Enquiry": ["Your account balance is", "Insufficient funds for this transaction", "Available balance"],
    "Transfer Instruction": ["Transfer successful", "Enter beneficiary account number", "Daily transfer limit"],
    "Transaction Alert": ["Your account has been credited", "Your account has been debited", "Transaction is pending"],
    "Error Message": ["Insufficient balance", "Network error occurred", "Please try again later"],
    "Account Security": ["Your account has been blocked", "Suspicious activity detected", "Do not share your PIN with anyone"],
    "Bank Charge Notification": ["Monthly maintenance fee deducted", "No charge for this transaction", "Transfer fee deducted"],
}
