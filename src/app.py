import streamlit as st
from openai import OpenAI
from google import genai
from groq import Groq
from core.config import config

def run_llm(provider: str, model_name: str, messages: list, max_tokens: int = 500):

    if provider == "openai":
        client = OpenAI(config.OPENAI_API_KEY)
        return client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
            reasoning_effort="minimal",
        ).choices[0].message.content

    elif provider == "google":
        client = genai.Client(config.GOOGLE_API_KEY)
        return client.models.generate_content(
            model=model_name,
            contents=[message["content"] for message in messages],
        ).text

    else:
        client = Groq(api_key=config.GROQ_API_KEY)
        return client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=max_tokens,
        ).choices[0].message.content

with st.sidebar:
    st.title("Settings")

    provider = st.selectbox("Provider", ["openai", "google", "groq"])
    if provider == "openai":
        model_name = st.selectbox("Model", ["gpt-5-nano", "gpt-5-mini", "gpt-5-micro", "gpt-5-pico"])
    elif provider == "google":
        model_name = st.selectbox("Model", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.5-pro-exp", "gemini-2.5-pro-exp-02-05"])
    else:
        model_name = st.selectbox("Model", ["llama-3.3-70b-versatile", "llama-3.3-70b-instruct", "llama-3.3-70b-chat", "llama-3.3-70b-chat-instruct"])
    
    st.session_state.provider = provider
    st.session_state.model_name = model_name

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Hello! I'm your AI assistant. How can I help you today?"}]

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if prompt := st.chat_input("Enter your message"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    st.spinner("Thinking...")

    with st.chat_message("assistant"):
        response = run_llm(st.session_state.provider, st.session_state.model_name, st.session_state.messages)
        st.write(response)
    st.session_state.messages.append({"role": "assistant", "content": response})