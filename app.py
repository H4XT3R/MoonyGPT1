import streamlit as st
from transformers import GPT2LMHeadModel, GPT2Tokenizer
import torch

st.set_page_config(page_title="MoonyGPT-1", page_icon="🌙", layout="centered")

# Load model
MODEL_PATH = "my_gpt_model"
tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

st.title("MoonyGPT-1")
st.write("Chat with MoonyGPT-1!")

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("You:", "")

def generate_response(prompt):
    inputs = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    outputs = model.generate(
        inputs,
        max_length=200,
        temperature=0.7,
        top_p=0.95,
        do_sample=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

if st.button("Send") and user_input.strip():
    st.session_state.history.append(f"You: {user_input}")
    prompt_text = "\n".join(st.session_state.history) + "\nAI:"
    reply = generate_response(prompt_text)
    st.session_state.history.append(f"AI: {reply}")
    st.text_area("Chat", "\n".join(st.session_state.history), height=400)
