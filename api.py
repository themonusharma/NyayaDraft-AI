import os
import tempfile
import importlib.util
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

# Dynamically load 2_rag_engine.py and 3_court_doc.py
def load_module(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

rag_mod = load_module("rag_engine", "2_rag_engine.py")
doc_mod = load_module("court_doc", "3_court_doc.py")

app = FastAPI(
    title="NyayaDraft-AI REST API",
    description="Bilingual BNS 2023 Legal Drafter, FIR Section Auditor & Hybrid RAG Engine",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize RAG Engine once at startup
engine = rag_mod.NyayaRAGEngine()

# Request Schemas
class AnalyzeRequest(BaseModel):
    user_input: str = Field(..., example="Accused broke the lock at night and stole Rs. 50,000 cash.")
    mode: str = Field(default="NEW_CASE", pattern="^(NEW_CASE|FIR_AUDIT)$")
    target_language: str = Field(default="English", pattern="^(English|Hindi)$")
    petitioner_name: str = Field(default="Ramesh Kumar")
    respondent_name: str = Field(default="State of Telangana & Accused")

class DocxExportRequest(AnalyzeRequest):
    court_name: str = Field(default="IN THE COURT OF HON'BLE CHIEF METROPOLITAN MAGISTRATE, HYDERABAD")
    fir_number: str = Field(default="FIR No. 112 / 2026")
    police_station: str = Field(default="P.S. Ameerpet, Hyderabad")

# System Routes
@app.get("/", tags=["System"])
def root():
    return {
        "message": "Welcome to NyayaDraft-AI REST API!",
        "docs_url": "http://localhost:8000/docs",
        "health_url": "http://localhost:8000/health"
    }

@app.get("/health", tags=["System"])
def health_check():
    return {"status": "healthy", "engine": "NyayaRAGEngine (FAISS + BM25 + Groq)"}

# Legal AI Routes
@app.post("/analyze", response_model=rag_mod.LegalAnalysisResponse, tags=["Legal AI"])
def analyze_legal_case(req: AnalyzeRequest):
    if not req.user_input.strip():
        raise HTTPException(status_code=400, detail="Input text cannot be empty.")
    try:
        result = engine.analyze_case(
            user_input=req.user_input,
            mode=req.mode,
            target_language=req.target_language,
            petitioner_name=req.petitioner_name,
            respondent_name=req.respondent_name
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/transcribe", tags=["Voice AI"])
async def transcribe_voice(audio: UploadFile = File(...)):
    suffix = os.path.splitext(audio.filename)[1] or ".wav"
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await audio.read())
            tmp_path = tmp.name
        text = engine.transcribe_audio(tmp_path)
        os.remove(tmp_path)
        return {"transcribed_text": text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/download-docx", tags=["Document Generation"])
def export_court_petition(req: DocxExportRequest):
    try:
        result = engine.analyze_case(
            user_input=req.user_input,
            mode=req.mode,
            target_language=req.target_language,
            petitioner_name=req.petitioner_name,
            respondent_name=req.respondent_name
        )
        docx_buffer = doc_mod.generate_court_docx(
            result,
            req.court_name,
            req.petitioner_name,
            req.respondent_name,
            req.fir_number,
            req.police_station
        )
        return StreamingResponse(
            docx_buffer,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": "attachment; filename=NyayaDraft_Petition.docx"}
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
