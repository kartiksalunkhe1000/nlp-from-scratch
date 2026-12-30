<div align="center">

[← Prev: Day 5](../day-05-birnn-transformers/README.md) · [🏠 Home](../README.md) · [Next: Day 7 →](../day-07-rag-pipeline-vectordbs/README.md)

# 🦜 Day 6 — GenAI Basics, LangChain & Your First RAG App

![Date](https://img.shields.io/badge/Date-30%20Dec%202026-informational?style=flat-square)
![Lectures](https://img.shields.io/badge/Covers-Lectures%20115--122-8957e5?style=flat-square)
![Demo](https://img.shields.io/badge/Script-langchain__chain__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 👋 Hey! What Today Is All About

Yesterday we understood how Transformers work under the hood. Today we step into the **Generative AI & LangChain** world — where we actually *connect* LLMs together to build useful apps! 😊

```mermaid
flowchart LR
    A["AI → ML → DL\n→ GenAI"] --> B["🤖 How LLMs\nAre Trained"]
    B --> C["🦜 LangChain\nEcosystem"]
    C --> D["🔗 First LCEL Chain\n(Prompt | LLM | Parser)"]
    D --> E["📚 First RAG App\n& Ollama Local"]
```

---

## 1️⃣ AI vs ML vs DL vs Generative AI

| Term | Simple Meaning | Everyday Example |
| --- | --- | --- |
| **AI** | Making computers act smart like humans | A chess-playing program ♟️ |
| **ML** *(inside AI)* | Learning from examples instead of fixed rules | Spam email filter 📧 |
| **DL** *(inside ML)* | Multi-layer neural networks | Face or voice recognition 🎙️ |
| **Generative AI** | **Creating new stuff** (text, images, code, audio) | ChatGPT drafting an email ✍️ |

> 💡 Easy way to remember: a spam filter **predicts** *"this is spam"*, while GenAI **writes** the reply for you!

---

## 2️⃣ How LLMs Get Smart (4 Steps)

1. **Pretraining:** Read tons of text and learn to predict the next token *(like a kid reading lots of books to learn a language)*.
2. **Fine-tuning:** Learn to follow instructions with clean Q&A examples.
3. **Human feedback:** People rate & compare answers so replies feel helpful and polite.
4. **Evaluation & deployment:** Safety + quality checks, then release!

**Quick Evolution Timeline:**
`ELIZA (1960s, rules)` → `RNN` → `LSTM / GRU` → **`Transformers (2017)`** → `BERT & GPT` → `GPT-4 / Claude / Gemini` + open models like `Llama 3` & `Gemma` 🚀

**How to pick an LLM?** Just like buying a car 🚗 — look at **quality**, **speed**, **cost per million tokens**, **best task** (reasoning vs coding), and **license** (proprietary vs open-weight).

---

## 3️⃣ The LangChain Ecosystem (Restaurant Analogy 🍽️)

Different providers (OpenAI, Google, Hugging Face, Meta) all have different APIs. **LangChain** gives you ready-made Lego pieces that snap together cleanly!

| Concept | In a Restaurant | What It Does |
| --- | --- | --- |
| **Prompt Template** | Order form 📋 | Fixed question format with `{input}` blanks |
| **LLM / Chat Model** | The Chef 👨‍🍳 | Writes the actual answer |
| **Output Parser** | The Waiter 🛎️ | Strips extra metadata & brings clean text |
| **LCEL Chain (`\|`)** | Order → Chef → Waiter | Pipes one step straight into the next! |
| **LangSmith** | Kitchen CCTV 📹 | Traces, debugs & evaluates every call |

*(Also handy: `langchain-core` for building blocks, `langchain-community` for integrations, and `LangServe` to turn a chain into a REST API.)*

---

## 4️⃣ Virtual Envs & Keeping API Keys Safe 🔐

- Always isolate each project in its own virtual environment (like separate notebooks for Maths and Science!).
- **NEVER hardcode API keys in Python or push them to GitHub!** Put them inside a `.env` file (added to `.gitignore`):
  ```env
  OPENAI_API_KEY=your-key-here
  LANGCHAIN_API_KEY=your-langsmith-key
  LANGCHAIN_PROJECT=GenAIApp
  ```
- **Watch out:** If a key is missing in `.env`, `os.getenv(...)` returns `None`, and assigning `os.environ[...] = None` raises a `TypeError`!

---

## 5️⃣ Your First LCEL Chain & Why We Need RAG

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI engineer."),
    ("user", "{input}"),
])
chain = prompt | ChatOpenAI(model="gpt-4o") | StrOutputParser()
print(chain.invoke({"input": "What is LangSmith?"}))
```

> 😅 **Funny catch:** When an older model (with an Oct 2023 cutoff) was asked about *LangSmith*, it didn't know it! LLMs don't know *everything* — and that's why we use **RAG (Retrieval-Augmented Generation)**!
>
> **RAG = Open-book exam 📖:** Load your data → Split into chunks → Embed into numbers → Save in a Vector DB (`FAISS` / `Chroma`) → Retrieve matching chunks → Let the LLM answer using that context!

### 🐛 Classic Beginner Bug to Avoid
When creating a `ChatPromptTemplate` for a stuff-documents chain, **don't forget `Question: {input}`** inside the template — otherwise only `{context}` reaches the LLM, and your question never gets passed to it!

*(Want **free, private, local** models with zero API bills? Try **Ollama**: `ollama pull gemma:2b` + `from langchain_ollama import OllamaLLM` — like cooking at home instead of ordering takeout! 🏠)*

> **Version note:** In LangChain v1, legacy helpers like `create_retrieval_chain` moved into `langchain-classic` (`pip install langchain-classic`).

---

## ▶️ Try the Offline Restaurant Chain Demo!

No OpenAI key needed — runs right in pure Python to show how `Prompt | LLM | OutputParser` pipes together:

```bash
python langchain_chain_demo.py
```

---

<div align="center">

[← Prev: Day 5](../day-05-birnn-transformers/README.md) · [🏠 Home](../README.md) · [Next: Day 7 →](../day-07-rag-pipeline-vectordbs/README.md)

</div>
