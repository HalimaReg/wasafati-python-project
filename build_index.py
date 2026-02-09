# ======================================================
# build_index.py
# إنشاء فهرس FAISS للوصفات (RAG Index)
# ======================================================

import os
from dotenv import load_dotenv
# ======================================================
# 🔐 ضعي مفتاح OpenAI الخاص بك هنا (سطر واحد فقط)
# ======================================================

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ======================================================
# استيراد مكتبات LangChain الحديثة
# ======================================================
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS


# ======================================================
# 1️⃣ تحميل جميع ملفات الوصفات من مجلد recipes
# ======================================================

print("📂 Loading recipes files recipes ...")

loader = DirectoryLoader(
    path="recipes",                 # مجلد الوصفات
    glob="**/*.txt",                # تحميل كل ملفات txt
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

if len(documents) == 0:
    raise ValueError("❌ No recipes files found in the folder recipes")

print(f"✅  Recipes file(s) have been loaded {len(documents)} ")


# ======================================================
# 2️⃣ تقسيم النصوص إلى مقاطع (Chunking)
# ======================================================

print("✂️ Splitting texts into chunks ...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,     # حجم المقطع
    chunk_overlap=50    # تداخل بسيط بين المقاطع
)

docs = text_splitter.split_documents(documents)

print(f"✅ Number of resulting chunks: {len(docs)}")


# ======================================================
# 3️⃣ إنشاء Embeddings باستعمال OpenAI
# ======================================================
# ⚠️ نحدد النموذج صراحة لتفادي أي تعارض أبعاد مع FAISS

print("🧠 Create Embeddings with OpenAI ...")

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)


# ======================================================
# 4️⃣ إنشاء وحفظ فهرس FAISS محليًا
# ======================================================

print("💾 Create the index FAISS and Saving it to disk ...")

vectorstore = FAISS.from_documents(docs, embeddings)

# حفظ الفهرس في مجلد faiss_recipes
vectorstore.save_local("faiss_recipes")

print("🎉 The page index created successfuly!")
print("📁 The index is saved in the folder : faiss_recipes")


# ======================================================
# نهاية الملف
# ======================================================
