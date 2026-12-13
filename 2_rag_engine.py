import os
import re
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

FAISS_INDEX_PATH = "data/bns_faiss.index"
CHUNKS_PATH = "data/bns_chunks.pkl"
GROQ_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b"
]
WHISPER_MODEL = "whisper-large-v3-turbo"
EMBEDDING_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
langfuse_client = Langfuse()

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
        default_factory=list,
        description="List of applicable NEW BNS 2023 sections. Return an empty list [] if the dispute is purely civil with no criminal offence."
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

def extract_clean_json(raw_text: str) -> str:
    """Safely extracts JSON object even if wrapped in markdown fences or extra text."""
    if not raw_text:
        return "{}"
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    return match.group(0) if match else cleaned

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
        query_vec = self.embed_model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_vec)
        _, faiss_indices = self.faiss_index.search(query_vec, k=8)
        faiss_ranks = {int(idx): rank for rank, idx in enumerate(faiss_indices[0]) if idx != -1}

        tokenized_query = query.lower().split()
        bm25_scores = self.bm25.get_scores(tokenized_query)
        bm25_top_indices = np.argsort(bm25_scores)[::-1][:8]
        bm25_ranks = {int(idx): rank for rank, idx in enumerate(bm25_top_indices)}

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
        return [self.chunks[idx] for idx in sorted_indices]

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
            "CRITICAL RULES:\n"
            "1. NEVER put repealed IPC numbers (302, 304, 304A, 307, 376, 379, 380, 392, 420, 421, 447, 506) in 'bns_section'. Put them ONLY in 'ipc_equivalent'.\n"
            "2. CIVIL VS CRIMINAL DISPUTE (STRICT): If the facts show a purely civil breach of contract, unpaid business loan, or failure to repay borrowed money where partial instalments were paid and there was NO dishonest intention from inception (and no fraudulent concealment of property under BNS 321), DO NOT force-fit BNS 318, 316, or 321. Return an empty list [] for 'applicable_bns_sections' and state in 'formal_facts_summary' and 'relief_sought' that the remedy lies in a Civil Recovery Suit.\n"
            "3. PRIVATE DEFENCE (SELF-DEFENCE): If a person causes harm or death while defending themselves or their family against an armed/lethal house-breaking attack, cite Right of Private Defence under BNS 34 & BNS 38 (Old IPC 96 & 100) rather than charging the defender with Murder (BNS 103).\n"
            "4. DO NOT add general 'Attempt' (BNS 62) if a specific offence/attempt (BNS 109, 63, 65) already applies.\n"
            "5. HOMICIDE VS NEGLIGENCE: Never charge BNS 101 alone (definition only). Use BNS 103 for intentional Murder (IPC 302), BNS 105 for Culpable Homicide (IPC 304), and BNS 106 ONLY for Death by Negligence/Accidents (IPC 304A)—NEVER for intentional attacks.\n"
            "6. THEFT VS ROBBERY: If theft involves force or hurt, apply BNS 309 (Robbery, IPC 392) instead of BNS 303.\n"
            "7. KEY BNS SECTIONS: Private Defence 34-44 | Rape 63-65 | Outraging Modesty 74 | Murder 103 | Culpable Homicide 105 | Negligence Death 106 | Attempt Murder 109 | Hurt 115 | Grievous Hurt 117-118 | Theft 303 | Snatching 304 | House Theft 305 | Extortion 308 | Robbery 309 | Breach of Trust 316 | Cheating 318 | Trespass 329 | Night House-breaking 331 | Intimidation 351.\n"
            "8. Use PETITIONER_NAME and RESPONDENT_NAME consistently in 'formal_facts_summary'.\n"
            "9. SPECIAL STATUTES NOTE: If facts involve a minor victim (POCSO Act), a juvenile accused under 18 (Juvenile Justice Act 2015), cybercrime (IT Act), cheque bounce (NI Act 138), or SC/ST atrocities, add a brief advisory note in 'reasoning' and 'relief_sought'.\n"
            "10. If mode is 'FIR_AUDIT', validate any correct BNS sections already applied, flag repealed IPC sections applied post-July 1, 2024, point out overcharging, and flag BNSS procedural lapses (e.g., BNSS 173 free FIR copy / Zero FIR).\n"
            "11. Write 'formal_facts_summary' and 'relief_sought' strictly in 'target_language' (English or Hindi).\n"
            "12. Output ONLY a raw, valid JSON object matching the schema. Do NOT include markdown backticks or extra commentary."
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
        context_str = "\n\n".join([f"[C{i+1}] {c['text'][:1200]}" for i, c in enumerate(retrieved_chunks)])

        system_prompt = self._get_system_prompt()
        schema_json = json.dumps(LegalAnalysisResponse.model_json_schema())

        user_prompt = (
            f"MODE: {mode} | LANG: {target_language} | PETITIONER: {petitioner_name} | RESPONDENT: {respondent_name}\n\n"
            f"CONTEXT:\n{context_str}\n\n"
            f"INPUT:\n{user_input}\n\n"
            f"RETURN VALID JSON MATCHING THIS SCHEMA:\n{schema_json}"
        )

        parsed_result = None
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
                    max_tokens=2500
                )
                raw_text = response.choices[0].message.content or "{}"
                clean_json = extract_clean_json(raw_text)
                parsed_result = LegalAnalysisResponse.model_validate_json(clean_json)
                break
            except Exception as e:
                last_error = e
                continue
        else:
            raise last_error
        parsed_result.retrieved_sources = [
            f"Source: {c.get('source', 'BNS/BNSS Bare Act')} | Page: {c.get('page', 'N/A')}\n{c['text']}"
            for c in retrieved_chunks
        ]
        return parsed_result

if __name__ == "__main__":
    engine = NyayaRAGEngine()
    res = engine.analyze_case("A person broke the lock of a house at night and stole Rs. 50,000 cash.")
    print(res.model_dump_json(indent=2))
