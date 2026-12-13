import os
import json
import pickle
import faiss
import numpy as np
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from groq import Groq
from langfuse import observe, Langfuse

load_dotenv()

# Configuration
FAISS_INDEX_PATH = "data/bns_faiss.index"
CHUNKS_PATH = "data/bns_chunks.pkl"
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
WHISPER_MODEL = "whisper-large-v3-turbo"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

# Initialize Clients
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
langfuse_client = Langfuse()

# Pydantic Schemas for Strict Grounding
class ApplicableSection(BaseModel):
    bns_section: str = Field(
        description="NEW BNS 2023 section number ONLY (e.g., '303(2)', '305(a)', '309(4)', '329(3)', '351(2)', '103(1)', '318(4)'). NEVER put old IPC numbers here."
    )
    title: str = Field(description="Official title of the BNS 2023 section")
    ipc_equivalent: str = Field(description="Corresponding repealed IPC section (e.g., 'IPC Section 380')")
    reasoning: str = Field(description="Why this BNS section applies based on the incident facts")

class LegalAnalysisResponse(BaseModel):
    mode: str = Field(description="Either 'NEW_CASE' or 'FIR_AUDIT'")
    target_language: str = Field(description="Output language: 'English' or 'Hindi'")
    applicable_bns_sections: List[ApplicableSection] = Field(
        description="List of applicable NEW BNS 2023 sections with repealed IPC mapping and reasoning"
    )
    fir_audit_findings: Optional[str] = Field(
        default=None,
        description="Detailed audit of police FIR errors, obsolete IPC sections post July 1, 2024, or overcharging. Null for NEW_CASE."
    )
    formal_facts_summary: str = Field(
        description="Formal court-ready statement of facts written strictly in the target_language"
    )
    relief_sought: str = Field(
        description="Formal legal prayer/relief sought from the court in target_language"
    )
    retrieved_sources: List[str] = Field(
        default_factory=list,
        description="Top retrieved legal text chunks used for grounding"
    )

class NyayaRAGEngine:
    def __init__(self):
        if not os.path.exists(FAISS_INDEX_PATH) or not os.path.exists(CHUNKS_PATH):
            raise FileNotFoundError("Database files missing. Run 1_build_db.py first.")

        self.embed_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        self.faiss_index = faiss.read_index(FAISS_INDEX_PATH)

        with open(CHUNKS_PATH, "rb") as f:
            self.chunks = pickle.load(f)

        tokenized_corpus = [doc["text"].lower().split() for doc in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    @observe(name="hybrid_retrieval")
    def hybrid_search(self, query: str, top_k: int = 4) -> List[dict]:
        # 1. Semantic Search via FAISS
        query_vec = self.embed_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vec)
        _, faiss_indices = self.faiss_index.search(query_vec, k=8)
        faiss_ranks = {int(idx): rank for rank, idx in enumerate(faiss_indices[0]) if idx != -1}

        # 2. Keyword Search via BM25
        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:8]
        bm25_ranks = {int(idx): rank for rank, idx in enumerate(bm25_top_indices)}

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        k_rrf = 60
        all_indices = set(faiss_ranks.keys()).union(set(bm25_ranks.keys()))

        for idx in all_indices:
            score = 0.0
            if idx in faiss_ranks:
                score += 1.0 / (k_rrf + faiss_ranks[idx] + 1)
            if idx in bm25_ranks:
                score += 1.0 / (k_rrf + bm25_ranks[idx] + 1)
            rrf_scores[idx] = score

        sorted_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:top_k]
        retrieved = [self.chunks[idx] for idx in sorted_indices]
        return retrieved

    @observe(name="whisper_transcribe")
    def transcribe_audio(self, audio_file_path: str) -> str:
        with open(audio_file_path, "rb") as file:
            transcription = groq_client.audio.transcriptions.create(
                file=(os.path.basename(audio_file_path), file.read()),
                model=WHISPER_MODEL,
                response_format="text"
            )
        return str(transcription)

    def _get_system_prompt(self) -> str:
        default_prompt = (
            "You are an expert Indian Legal AI Assistant specializing in Bharatiya Nyaya Sanhita (BNS) 2023 "
            "and Bharatiya Nagarik Suraksha Sanhita (BNSS) 2023, which replaced the IPC and CrPC on July 1, 2024.\n\n"
            "CRITICAL RULES ON SECTION SELECTION:\n"
            "1. NEVER copy repealed IPC section numbers (like 302, 304, 304A, 307, 376, 379, 380, 392, 420, 447, 506) into 'bns_section'. Put old numbers ONLY in 'ipc_equivalent'.\n"
            "2. DO NOT add general 'Attempt' sections (like BNS 62) if the substantive offence or specific attempt section (like BNS 109 for Attempt to Murder, or BNS 63/65 for completed sexual offences) already applies.\n"
            "3. HOMICIDE VS NEGLIGENCE DISTINCTION (STRICT): Never charge BNS 101 alone (it is only the definition of Murder). Apply BNS 103 for intentional Murder (Old IPC 302). Apply BNS 105 for Culpable Homicide not amounting to murder (Old IPC 304). Apply BNS 106 ONLY for Death by Rash or Negligent Act such as road accidents or medical negligence (Old IPC 304A)—NEVER apply BNS 106 to intentional attacks or fights.\n"
            "4. THEFT VS ROBBERY DISTINCTION: If theft involves physical force, hurt, wrongful restraint, or fear of instant hurt/death (e.g., forcibly snatching items during a scuffle), apply Robbery under BNS 309 (Old IPC 390/392) instead of Simple Theft (BNS 303).\n"
            "5. Always verify the NEW BNS 2023 section numbers from the retrieved context:\n"
            "   * Sexual Offences / Rape: BNS 63, 64, 65 (Old IPC 376) | Assault/Outraging Modesty: BNS 74 (Old IPC 354)\n"
            "   * Murder: BNS 103 (Old IPC 302) | Culpable Homicide: BNS 105 (Old IPC 304) | Death by Negligence: BNS 106 (Old IPC 304A) | Attempt to Murder: BNS 109 (Old IPC 307)\n"
            "   * Voluntarily Causing Hurt: BNS 115 (Old IPC 323)\n"
            "   * Theft: BNS 303 (Old IPC 379) | Theft in Dwelling House: BNS 305 (Old IPC 380)\n"
            "   * Robbery: BNS 309 (Old IPC 392)\n"
            "   * Cheating: BNS 318 (Old IPC 420)\n"
            "   * Criminal Trespass / House-trespass: BNS 329 (Old IPC 447) | House-breaking by night: BNS 331 (Old IPC 457)\n"
            "   * Criminal Intimidation: BNS 351 (Old IPC 506)\n"
            "6. PARTY NAMES CONSISTENCY: Use the provided PETITIONER_NAME and RESPONDENT_NAME consistently in 'formal_facts_summary' unless the input text explicitly clarifies a different role (e.g., State as co-respondent).\n"
            "7. SPECIAL ACTS DISCLAIMER RULE: This system covers general criminal laws (BNS/BNSS). If the facts involve a minor/child (under 18 years), cybercrime, cheque bounce, domestic violence, or caste-based atrocities, apply the relevant BNS sections AND explicitly include a short advisory note in 'reasoning' and 'relief_sought' stating that special statutes (such as POCSO Act 2012, IT Act 2000, NI Act 1881, or SC/ST Act) may also apply.\n"
            "8. If mode is 'FIR_AUDIT', flag any repealed IPC sections applied after July 1, 2024, and point out overcharging or procedural lapses.\n"
            "9. Write 'formal_facts_summary' and 'relief_sought' strictly in the requested 'target_language' (English or Hindi) using formal Indian court drafting terminology.\n"
            "10. Return valid JSON matching the exact schema requested."
        )
        try:
            prompt_obj = langfuse_client.get_prompt("nyayascan-legal-prompt")
            return prompt_obj.compile()
        except Exception:
            return default_prompt

    @observe(name="generate_legal_analysis")
    def analyze_case(
        self,
        user_input: str,
        mode: str = "NEW_CASE",
        target_language: str = "English",
        petitioner_name: str = "",
        respondent_name: str = ""
    ) -> LegalAnalysisResponse:
        retrieved_chunks = self.hybrid_search(user_input, top_k=4)
        context_str = "\n\n".join([f"[Chunk {i+1}]\n{c['text']}" for i, c in enumerate(retrieved_chunks)])

        system_prompt = self._get_system_prompt()
        schema_json = json.dumps(LegalAnalysisResponse.model_json_schema(), indent=2)

        user_prompt = (
            f"MODE: {mode}\n"
            f"TARGET_LANGUAGE: {target_language}\n"
            f"PETITIONER_NAME: {petitioner_name}\n"
            f"RESPONDENT_NAME: {respondent_name}\n\n"
            f"RETRIEVED LEGAL CONTEXT:\n{context_str}\n\n"
            f"CASE / FIR INPUT:\n{user_input}\n\n"
            f"OUTPUT JSON SCHEMA:\n{schema_json}"
        )

        raw_json = "{}"
        last_error = None

        for model_name in GROQ_MODELS:
            try:
                response = groq_client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=0.1,
                    max_tokens=2000,
                    response_format={"type": "json_object"}
                )
                raw_json = response.choices[0].message.content or "{}"
                break
            except Exception as e:
                last_error = e
                continue
        else:
            raise last_error

        parsed_result = LegalAnalysisResponse.model_validate_json(raw_json)

        # Attach retrieved chunks for UI citation transparency
        parsed_result.retrieved_sources = [
            f"Source: {c.get('source', 'BNS/BNSS Bare Act')} | Page: {c.get('page', 'N/A')}\n{c['text']}"
            for c in retrieved_chunks
        ]
        return parsed_result


if __name__ == "__main__":
    engine = NyayaRAGEngine()
    sample_query = "A person broke the lock of a house at night and stole Rs. 50,000 cash."
    res = engine.analyze_case(sample_query, mode="NEW_CASE", target_language="English")
    print(res.model_dump_json(indent=2))
