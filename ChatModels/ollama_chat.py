
import streamlit as st
from langchain_ollama import ChatOllama

# -----------------------------
# Page Config
# -----------------------------
st.set_page_config(
    page_title="Local AI Chatbot",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------
# Dark Theme Styling
# -----------------------------
st.markdown("""
<style>
    .stApp {
        background-color: #0b0f19;
    }

    .main-title {
        font-size: 40px;
        font-weight: 800;
        color: #f8fafc;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 16px;
        color: #94a3b8;
        margin-bottom: 20px;
    }

    .info-card {
        background: #111827;
        border: 1px solid #374151;
        border-radius: 14px;
        padding: 15px;
        margin-bottom: 15px;
        color: #e5e7eb;
    }

    .chat-container {
        border-radius: 12px;
        padding: 10px;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")

    selected_model = st.selectbox(
        "Choose Model",
        ["tinyllama", "llama3.2", "mistral", "gemma"],
        index=0
    )

    temperature = st.slider(
        "Creativity",
        0.0, 1.0, 0.7, 0.1
    )

    st.write("---")

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.write("---")
    st.caption("Runs locally using Ollama")

# -----------------------------
# Load Model
# -----------------------------
@st.cache_resource
def load_model(model_name, temp):
    return ChatOllama(
        model=model_name,
        temperature=temp
    )

model = load_model(selected_model, temperature)

# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">💬 Local AI Chatbot</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Chat with your local Ollama model. Conversations stay on your machine.</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    <div class="info-card">
        <b>Model:</b> Local LLM &nbsp; | &nbsp;
        <b>Memory:</b> Session-based &nbsp; | &nbsp;
        <b>Privacy:</b> 100% Local
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# Session State
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -----------------------------
# Welcome Message
# -----------------------------
if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.write("👋 Hi! I’m your local AI assistant. Ask me anything.")

# -----------------------------
# Chat History
# -----------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

# -----------------------------
# Input
# -----------------------------
user_input = st.chat_input("Type your message...")

if user_input:
    # Add user message
    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    # Build conversation context
    conversation = ""
    for msg in st.session_state.messages:
        conversation += f"{msg['role']}: {msg['content']}\n"

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = model.invoke(conversation)
                reply = response.content

                st.write(reply)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": reply
                })

            except Exception as e:
                st.error(f"Error: {e}")
                st.info("Make sure Ollama is running and model is installed.")

# -----------------------------
# Footer
# -----------------------------
st.write("---")
st.caption("Built with Streamlit + LangChain + Ollama")