---
title: NyayaDraft-AI
emoji: ⚖️
colorFrom: blue
colorTo: indigo
sdk: streamlit
app_file: app.py
pinned: false
---

# ⚖️ NyayaDraft-AI: Bilingual BNS Legal Drafter & FIR Section Auditor

![Python](https://shields.io)
![Streamlit](https://shields.io)
![FastAPI](https://shields.io)
![Groq](https://shields.io)
![FAISS](https://shields.io)
![Langfuse](https://shields.io)

**NyayaDraft-AI** is a production-grade Bilingual Legal Generative AI assistant built for India's criminal law transition from IPC/CrPC to **Bharatiya Nyaya Sanhita (BNS) 2023** and **Bharatiya Nagarik Suraksha Sanhita (BNSS) 2023**.

It helps advocates, law students, and litigants draft court-ready petitions from Hindi/English/Hinglish text or voice notes, and audits police FIRs for obsolete IPC sections or overcharging.

---

## 🏗️ End-to-End Hybrid RAG Architecture

```mermaid
flowchart TD
    subgraph Input["1. Multimodal User Input"]
        A1["🎙️ Voice Input<br/>(Hindi / English / Hinglish)"] --> B1["Groq Whisper<br/>(whisper-large-v3-turbo)"]
        A2["📝 Case Facts / Text"] --> C1["Unified Query"]
        A3["📄 Uploaded FIR PDF"] --> B2["PyMuPDF Parser"]
        B1 --> C1
        B2 --> C1
    end

    subgraph Retrieval["2. Hybrid RAG Retrieval Engine (1,750+ Chunks)"]
        C1 --> D1["Dense Embedding<br/>(paraphrase-multilingual-MiniLM-L12-v2)"]
        C1 --> D2["Sparse Tokenizer<br/>(BM25 Keyword Search)"]
        D1 --> E1["FAISS Vector Index<br/>(Top-8 Semantic)"]
        D2 --> E2["BM25Okapi Index<br/>(Top-8 Exact Section/Term)"]
        E1 --> F["Reciprocal Rank Fusion (RRF)<br/>Top-6 Re-ranked Bare Act Chunks"]
        E2 --> F
    end

    subgraph Generation["3. Grounded Legal Reasoning & Observability"]
        F --> G["Groq LLM Engine<br/>(openai/gpt-oss-120b)"]
        P["Langfuse Prompt Management<br/>& Live Trace Observability"] <--> G
        G --> H["Pydantic Schema Validation<br/>(Strict BNS Mapping & Anti-Hallucination)"]
    end

    subgraph Output["4. Court-Ready Outputs"]
        H --> I1["⚖️ Applicable BNS Sections<br/>& Repealed IPC Comparison"]
        H --> I2["🔍 FIR Audit & Overcharging Report"]
        H --> I3["📚 Bare Act Source Citations"]
        H --> I4["📥 Formatted Court Petition (.docx)"]
    end

    style Input fill:#eef6ff,stroke:#3b82f6,stroke-width:1.5px
    style Retrieval fill:#f0fdf4,stroke:#22c55e,stroke-width:1.5px
    style Generation fill:#faf5ff,stroke:#a855f7,stroke-width:1.5px
    style Output fill:#fff7ed,stroke:#f97316,stroke-width:1.5px
```

---

## ✨ Key Capabilities
* **Hybrid Search with Reciprocal Rank Fusion (RRF):** Combines dense multilingual embeddings (**FAISS**) with exact legal keyword matching (**BM25**) across **1,758 structured chunks** from BNS 2023, BNSS 2023, and official IPC/CrPC comparison summaries.
* **FIR Section Auditor:** Automatically flags repealed IPC sections applied after July 1, 2024, detects statutory overcharging (e.g., applying BNS 103 without death), and highlights procedural lapses under BNSS.
* **Bilingual Voice-to-Petition:** Converts spoken Hindi, English, or Hinglish incident descriptions into formal English or Hindi court pleadings using **Groq Whisper**.
* **Anti-Hallucination Grounding:** Enforces strict **Pydantic** structured outputs and exposes the exact retrieved Bare Act chunks used to justify every section.
* **Decoupled REST API & Observability:** Includes a **FastAPI** backend (`/analyze`, `/transcribe`, `/download-docx`) alongside **Langfuse** tracing for latency, token usage, and prompt versioning.

---

## 📂 Project Structure
```text
NyayaDraft-AI/
├── 1_build_db.py          # PDF chunking & FAISS/BM25 index builder
├── 2_rag_engine.py        # Hybrid RAG engine, RRF fusion, Groq LLM & Langfuse tracing
├── 3_court_doc.py         # Automated Indian court pleading .docx generator
├── app.py                 # Streamlit interactive web application
├── api.py                 # FastAPI REST backend with Swagger docs (/docs)
├── data/
│   ├── bns_faiss.index    # Pre-built FAISS vector index
│   └── bns_chunks.pkl     # Serialized legal chunks & metadata
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

---

## ⚙️ Local Setup & Execution

1. **Clone the repository & install dependencies:**
   ```bash
   git clone https://github.com
   cd NyayaDraft-AI
   pip install -r requirements.txt
   ```

2. **Configure environment variables (`.env`):**
   ```env
   GROQ_API_KEY=your_groq_api_key
   LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
   LANGFUSE_SECRET_KEY=your_langfuse_secret_key
   LANGFUSE_HOST=https://langfuse.com
   ```

3. **Run the Streamlit UI:**
   ```bash
   streamlit run app.py
   ```

4. **Run the FastAPI Backend (Optional):**
   ```bash
   uvicorn api:app --reload --port 8000
   ```
   *(Visit `http://localhost:8000/docs` for interactive Swagger API documentation)*

---

## ⚠️ Disclaimer
*This tool is built for legal research, educational assistance, and preliminary drafting support under BNS/BNSS 2023. It does not constitute formal legal advice.*
