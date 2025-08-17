import streamlit as st
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema.messages import HumanMessage, AIMessage

# Set API key
os.environ['GOOGLE_API_KEY'] = "API_KEY"

# Load model
@st.cache_resource
def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0)

llm = get_llm()

# Prompt Template
prompt_chat = ChatPromptTemplate.from_template("""
Anda adalah asisten AI yang ahli dalam matematika.

Jika pengguna memasukkan angka yang dipisahkan oleh spasi (misal 10 20 30), hitung rata-rata, median, dan modus.
Jika masukan user bukan berupa angka, balas dengan "Input tidak valid."     

Masukan dari user:                                               
Input: {user_input}   
Output:                                                                                                                                                                                    

""")

# Streamlit UI
st.title("Chatbot Matematika Sederhana")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

def next_number(user_input):
    messages = prompt_chat.format_messages(user_input=user_input)
    return llm(messages).content

user_input = st.chat_input("Masukkan angka...")

if user_input:
    st.session_state.chat_history.append(HumanMessage(content=user_input))

    response = next_number(user_input)

    st.session_state.chat_history.append(AIMessage(content=response))

    with st.chat_message("assistant"):
        st.markdown(response)

for msg in st.session_state.chat_history:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    else:
        with st.chat_message("assistant"):
            st.markdown(msg.content)
