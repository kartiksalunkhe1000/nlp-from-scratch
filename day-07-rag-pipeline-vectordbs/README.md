<div align="center">

[← Prev: Day 6](../day-06-genai-langchain-basics/README.md) · [🏠 Home](../README.md)

# 🔍 Day 7 — Complete RAG Pipeline & Vector Databases

![Date](https://img.shields.io/badge/Date-30%20Dec%202026-informational?style=flat-square)
![Lectures](https://img.shields.io/badge/Covers-Lectures%20123--132-8957e5?style=flat-square)
![Demo](https://img.shields.io/badge/Script-rag__pipeline__demo.py-3776AB?style=flat-square&logo=python&logoColor=white)

</div>

---

## 👋 Putting the Full RAG Puzzle Together!

Today we zoom into every single step of a real **RAG (Retrieval-Augmented Generation)** pipeline — from reading raw files to semantic search with **FAISS** and **Chroma**! 🧩

```mermaid
flowchart LR
    A["📥 Load\n(TXT, PDF, Web,\nXML, ArXiv, Wiki)"] --> B["✂️ Split\n(Chunks + Overlap)"]
    B --> C["🔢 Embed\n(Text → Vectors)"]
    C --> D["🗄️ Store\n(FAISS / Chroma)"]
    D --> E["🔎 Retrieve\n(Top-k matches)"]
    E --> F["💬 Generate\n(LLM Answer)"]
```

---

## 1️⃣ Document Loaders (Turning Any Source Into `Document`)

Think of a **courier company** 📦 — no matter where a parcel comes from, it gets the same label:
**`Document(page_content=..., metadata=...)`** *(where `metadata` remembers the source/page number!)*

| Loader | Source | Quick Tip |
| --- | --- | --- |
| `TextLoader` | `.txt` files | Pass `encoding='utf-8'` for Hindi/non-ASCII! |
| `PyPDFLoader` | PDFs | One `Document` per page (scanned PDFs need OCR) |
| `WebBaseLoader` | Web pages | Pair with `bs4.SoupStrainer` to skip ads & menus! |
| `ArxivLoader` | Research papers | Search by arXiv ID (e.g., `"1706.03762"` for Transformers!) |
| `WikipediaLoader` | Wikipedia | Great for quick topic summaries |
| `ElementTree` (built-in) | XML records | One `Document` per `<record>` gives cleaner search! |

---

## 2️⃣ Text Splitters (Don't Eat the Whole Pizza in One Bite! 🍕)

LLMs have limited context windows, and smaller chunks make search sharper:
- **`chunk_size`** = max slice size
- **`chunk_overlap`** = small shared overlap between slices so sentences don't get cut mid-thought!

| Splitter | Best For |
| --- | --- |
| **`RecursiveCharacterTextSplitter`** ⭐ | Default choice! Tries `\n\n` → `\n` → space → char |
| `CharacterTextSplitter` | One fixed separator *(default is **`\n\n`**, not `/`!)* |
| `HTMLHeaderTextSplitter` | Web docs — keeps `h1/h2/h3` headings in metadata! |
| `RecursiveJsonSplitter` | Big nested JSON/API responses (`convert_lists=True` for lists) |

> 💡 **Remember:** Already have `Document` objects? Use `.split_documents()`. Just raw strings? Use `.create_documents([text])` or `.split_text()`.

---

## 3️⃣ Embeddings (A Map of Meaning 🗺️)

Like latitude/longitude on Google Maps, embeddings place **similar meanings close together** (e.g., `chai` & `coffee` near each other; `truck` far away!).

| Model | Dimensions | Where It Runs |
| --- | :-: | --- |
| OpenAI `text-embedding-3-large` | `3072` *(can shrink!)* | Cloud (paid) |
| Ollama `gemma:2b` | `2048` | Local (free) |
| Ollama `mxbai-embed-large` | `1024` | Local (free, dedicated embedding!) |
| HuggingFace `all-MiniLM-L6-v2` | `384` | Local (free & fast!) |

> ⚠️ **Golden Rule:** Never compare vectors from two different embedding models! If you switch models, **rebuild your vector store**.

---

## 4️⃣ Vector Stores: FAISS vs Chroma

Normal databases search for *exact words*; vector stores search for **meaning**!

| Feature | ⚡ FAISS | 🗄️ Chroma |
| --- | --- | --- |
| **What is it?** | Meta's fast similarity search library | Open-source vector database (Apache 2.0) |
| **Save / Load** | `save_local()` / `load_local()` | `persist_directory="./chroma_db"` (SQLite) |
| **Saved files** | `index.faiss` + `index.pkl` | `chroma.sqlite3` + binary index files |
| **Watch out!** | Only load `.pkl` / `allow_dangerous_deserialization=True` from **trusted files!** | Re-running `from_documents()` duplicates chunks — just load if the folder exists! |

- **Score tip:** Both return **L2 distance** — **lower score = closer match!** *(Think: 2 km shop vs 10 km shop.)*
- **Retriever vs Vector Store:** The store *holds* the vectors; `.as_retriever(search_kwargs={"k": 2})` is the friendly *"give question, get docs"* interface that plugs into chains!
- Remember: `similarity_search()` only **finds** chunks — pair it with an LLM to actually **write** the final answer!

---

## 5️⃣ Handy Error Cheat Sheet

| Common Error | Why & Quick Fix |
| --- | --- |
| `TypeError: str expected, not NoneType` | Missing key in `.env` |
| `ModuleNotFoundError: langchain.chains` | LangChain v1 → use `langchain_classic` |
| `Connection refused (11434)` | Ollama app isn't running |
| `model not found` | Run `ollama pull <model>` first |
| `Chunk longer than specified` | Use `RecursiveCharacterTextSplitter` |
| Duplicate results in Chroma | Load existing `chroma_db` instead of re-adding |

---

## 🎤 Quick Interview Q&A

<details>
<summary><b>Click to revise 8 quick RAG & LangChain questions!</b></summary>

<br>

1. **Why LangChain?** Connects loaders, splitters, stores & models with one consistent interface.
2. **What is LCEL?** Chaining steps together with the `|` operator.
3. **Why RAG over fine-tuning?** Cheaper & instantly updatable for fresh/private facts; fine-tuning is better for changing style or behavior.
4. **Why `chunk_overlap`?** Keeps meaning from breaking right at chunk boundaries.
5. **Embedding vs LLM?** Embedding turns text into numbers; LLM generates text.
6. **Vector store vs Retriever?** Store holds vectors; retriever exposes a clean `.invoke(query)` search interface.
7. **Limit of a Stuff chain?** All retrieved docs go into one prompt — too many docs overflow the context window!
8. **What does LangSmith do?** Traces, debugs, evaluates & monitors every LLM step.

</details>

---

## ▶️ Run Offline RAG Pipeline Demo!

Pure Python + NumPy — simulates `Document` loading, overlapping chunking, toy embeddings, L2 distance search (like FAISS!), and retriever `k=2` with zero downloads or API keys:

```bash
python rag_pipeline_demo.py
```

---

<div align="center">

[← Prev: Day 6](../day-06-genai-langchain-basics/README.md) · [🏠 Home](../README.md)

</div>
