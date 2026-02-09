# ============================================
# app.py
# تطبيق "وصفاتي" - Chatbot وصفات باستعمال RAG
# ============================================

import os
import streamlit as st
from dotenv import load_dotenv

# 🔐 ضعّي مفتاح OpenAI هنا (نفس المفتاح المستعمل في build_index.py)

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# استيراد مكتبات LangChain الحديثة
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


# ============================================
# إعداد واجهة Streamlit
# ============================================

st.set_page_config(
    page_title="🍲 My Recipe ",
    page_icon="🍲",
    layout="centered"
)

st.title("🍲 My Recipe")
st.write(" Successful cooking recipes 👩‍🍳")


# ============================================
# تحميل Embeddings وفهرس FAISS
# ============================================

@st.cache_resource
def load_vectorstore():
    embeddings = OpenAIEmbeddings()

    vectorstore = FAISS.load_local(
        "faiss_recipes",                 # مجلد الفهرس
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore


vectorstore = load_vectorstore()
retriever = vectorstore.as_retriever()


# ============================================
# إنشاء نموذج اللغة (LLM)
# ============================================

llm = ChatOpenAI(
    model="gpt-4o-mini",   # نموذج خفيف وسريع
    temperature=0.7
)


# ============================================
# قالب البرومبت (Prompt)
# ============================================

prompt = ChatPromptTemplate.from_template("""
You are an intelligent assistant specialized in cooking recipes.

Instructions:
- Answer strictly based on the available recipes.
- Always answer in English.
- If the information is not found, say: "I do not have enough information."

Question:
{question}
""")


# ============================================
# إنشاء سلسلة RAG الحديثة
# ============================================

rag_chain = (
    {"question": RunnablePassthrough(), "context": retriever}
    | prompt
    | llm
)


# ============================================
# واجهة المستخدم
# ============================================

user_question = st.text_input(
    "📝 white a question:",
    placeholder=" Exemple: How to prepare Couscous ?"
)

if st.button("🍽️Ask"):
    if user_question.strip() == "":
        st.warning("Please enter a question")
    else:
        with st.spinner("⏳ Searching for recipes..."):
            response = rag_chain.invoke(user_question)

        st.success("📖 Answer :")
        st.write(response.content)


# ============================================
# تذييل بسيط
# ============================================

st.markdown("---")
st.caption(" Small Project for RAG + LangChain + OpenAI")
