import os
import tempfile
import importlib.util
from datetime import datetime
import pymupdf
import streamlit as st
from streamlit_mic_recorder import mic_recorder

# Dynamic imports for numbered module files
def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

rag_mod = load_module("rag_engine", "2_rag_engine.py")
doc_mod = load_module("court_doc", "3_court_doc.py")

st.set_page_config(page_title="NyayaDraft-AI | BNS Legal Drafter & FIR Auditor", layout="wide")

@st.cache_resource
def get_engine():
    return rag_mod.NyayaRAGEngine()

engine = get_engine()

def render_court_document_preview(result, court_name, petitioner_name, respondent_name, fir_number, police_station, place_name):
    sections_rows = ""
    if result.applicable_bns_sections:
        for sec in result.applicable_bns_sections:
            sections_rows += (
                f"<tr>"
                f"<td style='border:1px solid #333; padding:8px;'><b>Sec. {sec.bns_section} BNS</b></td>"
                f"<td style='border:1px solid #333; padding:8px;'>{sec.title}</td>"
                f"<td style='border:1px solid #333; padding:8px;'>{sec.ipc_equivalent}</td>"
                f"<td style='border:1px solid #333; padding:8px;'>{sec.reasoning}</td>"
                f"</tr>"
            )
    else:
        sections_rows = (
            "<tr><td colspan='4' style='border:1px solid #333; padding:8px; text-align:center;'>"
            "<i>No Criminal Offence under BNS 2023 (Purely Civil / Contractual Dispute)</i></td></tr>"
        )

    sub_heading = (
        f"APPLICATION U/S 175(3) / 528 BNSS FOR SECTION ALTERATION / BAIL<br>IN {fir_number}<br>P.S.: {police_station}"
        if result.mode == "FIR_AUDIT"
        else (
            "CRIMINAL COMPLAINT / APPLICATION U/S 175(3) BNSS<br>CASE NO. _________ OF 2026"
            if result.applicable_bns_sections
            else "CIVIL RECOVERY SUIT / LEGAL NOTICE<br>SUIT NO. _________ OF 2026"
        )
    )

    audit_block = ""
    if result.mode == "FIR_AUDIT" and result.fir_audit_findings:
        audit_block = (
            "<p style='margin-top:16px;'><b>GROUNDS FOR SECTION AUDIT &amp; OBJECTION TO POLICE FIR:</b></p>"
            f"<p style='text-align:justify; color:#8b0000;'>{result.fir_audit_findings}</p>"
        )

    html_preview = (
        "<div style='background-color:#ffffff; color:#111111; padding:36px 42px; border:1px solid #cccccc; "
        "border-radius:6px; font-family:\"Times New Roman\", Times, serif; line-height:1.6; "
        "box-shadow: 0 2px 8px rgba(0,0,0,0.08); margin-top:12px; margin-bottom:18px;'>"
        f"<h3 style='text-align:center; margin-bottom:4px; text-transform:uppercase;'>{court_name}</h3>"
        f"<p style='text-align:right; font-weight:bold; font-size:14px;'>{sub_heading}</p>"
        f"<p><b>IN THE MATTER OF:</b><br><br><b>{petitioner_name}</b><br>... PETITIONER / PLAINTIFF</p>"
        "<p style='text-align:center; font-weight:bold;'>VERSUS</p>"
        f"<p><b>{respondent_name}</b><br>... RESPONDENT / DEFENDANT</p>"
        "<p style='margin-top:18px;'><b>APPLICABLE BHARATIYA NYAYA SANHITA (BNS) 2023 PROVISIONS:</b></p>"
        "<table style='width:100%; border-collapse:collapse; font-size:14px; margin-bottom:16px;'>"
        "<thead><tr style='background-color:#f2f2f2;'>"
        "<th style='border:1px solid #333; padding:8px; text-align:left;'>BNS Section</th>"
        "<th style='border:1px solid #333; padding:8px; text-align:left;'>Offence Title</th>"
        "<th style='border:1px solid #333; padding:8px; text-align:left;'>Old IPC Mapping</th>"
        "<th style='border:1px solid #333; padding:8px; text-align:left;'>Legal Applicability</th>"
        "</tr></thead>"
        f"<tbody>{sections_rows}</tbody>"
        "</table>"
        f"{audit_block}"
        "<p><b>MOST RESPECTFULLY SHOWETH:</b></p>"
        f"<p style='text-align:justify;'>{result.formal_facts_summary}</p>"
        "<p><b>PRAYER:</b></p>"
        f"<p style='text-align:justify;'>{result.relief_sought}</p>"
        "<div style='display:flex; justify-content:space-between; margin-top:32px; font-weight:bold;'>"
        f"<div>PLACE: {place_name.upper()}<br>DATE: {datetime.now().strftime('%d-%m-%Y')}</div>"
        "<div style='text-align:right;'>PETITIONER / PLAINTIFF<br>THROUGH COUNSEL<br><br>ADVOCATE</div>"
        "</div></div>"
    )
    st.markdown(html_preview, unsafe_allow_html=True)

def render_results_section(result, key_prefix):
    st.success("Legal Analysis & Draft Ready!")

    if result.mode == "FIR_AUDIT" and result.fir_audit_findings:
        st.error(f"**FIR Section Audit Findings:**\n\n{result.fir_audit_findings}")

    st.markdown("### Applicable BNS Sections & IPC Mapping")
    if result.applicable_bns_sections:
        for sec in result.applicable_bns_sections:
            st.info(f"**BNS Section {sec.bns_section}: {sec.title}** ({sec.ipc_equivalent})\n\n{sec.reasoning}")
    else:
        st.warning(
            "**Civil Dispute Detected (No Criminal Offence under BNS 2023):**\n\n"
            "Based on the facts provided, there is no criminal offence (such as Cheating u/s 318 or Concealment u/s 321 BNS). "
            "The appropriate legal remedy is a **Civil Suit for Recovery**."
        )

    if result.retrieved_sources:
        with st.expander("View Retrieved BNS/BNSS Source Citations (Anti-Hallucination Grounding)"):
            for idx, src in enumerate(result.retrieved_sources, 1):
                st.markdown(f"**[Citation {idx}]**")
                st.code(src, language="text")

    with st.expander("Preview Full Court Petition Document (Before Download)", expanded=True):
        render_court_document_preview(
            result, court_name, petitioner_name, respondent_name, fir_number, police_station, place_name
        )

    docx_buffer = doc_mod.generate_court_docx(
        result, court_name, petitioner_name, respondent_name, fir_number, police_station
    )
    st.download_button(
        label="Download Court Petition (.docx)",
        data=docx_buffer,
        file_name=f"NyayaDraft_{key_prefix}.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        key=f"dl_{key_prefix}"
    )

st.title("NyayaDraft-AI: Bilingual BNS Legal Drafter & FIR Section Auditor")
st.caption("Powered by Hybrid RAG (FAISS + BM25 + RRF), Groq LLM, Whisper Voice & Langfuse Observability")

with st.sidebar:
    st.header("Court & Party Details")
    target_lang = st.selectbox("Output Draft Language", ["English", "Hindi"])
    court_name = st.text_input("Court Name", "IN THE COURT OF HON'BLE CHIEF METROPOLITAN MAGISTRATE, HYDERABAD")
    place_name = st.text_input("Place", "HYDERABAD")
    petitioner_name = st.text_input("Petitioner / Complainant Name", "Ramesh Kumar")
    respondent_name = st.text_input("Respondent / Accused Name", "State of Telangana & Suresh Rao")
    fir_number = st.text_input("FIR No. & Year (for FIR Audit)", "FIR No. 112 / 2026")
    police_station = st.text_input("Police Station", "P.S. Ameerpet, Hyderabad")

tab1, tab2 = st.tabs(["New Case Drafter", "FIR Section Auditor"])

with tab1:
    st.subheader("Draft a New Case Petition (Text or Voice Input)")
    col1, col2 = st.columns([3, 1])

    with col2:
        st.write("Record Voice (Hindi / English / Hinglish):")
        audio_data = mic_recorder(start_prompt="Start Recording", stop_prompt="Stop Recording", key="mic1")

    transcribed_text = ""
    if audio_data and audio_data.get("bytes"):
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
            tmp_audio.write(audio_data["bytes"])
            tmp_path = tmp_audio.name
        with st.spinner("Transcribing audio via Groq Whisper..."):
            transcribed_text = engine.transcribe_audio(tmp_path)
        os.remove(tmp_path)

    with col1:
        case_story = st.text_area(
            "Describe the incident facts in Hindi, English, or Hinglish:",
            value=transcribed_text,
            height=160,
            placeholder="Example: On 12-12-2026 at 11:30 PM, accused broke the door lock and stole Rs. 50,000..."
        )

    if st.button("Generate BNS Analysis & Court Draft", type="primary", key="btn_new"):
        if not case_story.strip():
            st.warning("Please enter or record the case facts first.")
        else:
            with st.spinner("Retrieving BNS provisions & generating legal draft..."):
                st.session_state["new_case_result"] = engine.analyze_case(
                    case_story,
                    mode="NEW_CASE",
                    target_language=target_lang,
                    petitioner_name=petitioner_name,
                    respondent_name=respondent_name
                )

    if "new_case_result" in st.session_state:
        render_results_section(st.session_state["new_case_result"], "Petition")

with tab2:
    st.subheader("Audit Police FIR for Wrong / Obsolete IPC Sections")
    uploaded_fir = st.file_uploader("Upload FIR PDF (Optional)", type=["pdf"])
    extracted_fir_text = ""

    if uploaded_fir is not None:
        pdf_doc = pymupdf.open(stream=uploaded_fir.read(), filetype="pdf")
        for page in pdf_doc:
            extracted_fir_text += page.get_text("text") + "\n"

    fir_text = st.text_area(
        "Paste FIR Text or Applied Sections + Incident Summary:",
        value=extracted_fir_text,
        height=180,
        placeholder="Example: FIR dated 15-08-2026 registered u/s 420 IPC and 103 BNS..."
    )

    if st.button("Audit FIR & Generate Alteration Petition", type="primary", key="btn_audit"):
        if not fir_text.strip():
            st.warning("Please upload an FIR PDF or paste the FIR details first.")
        else:
            with st.spinner("Auditing FIR sections against BNS 2023 & BNSS..."):
                st.session_state["audit_result"] = engine.analyze_case(
                    fir_text,
                    mode="FIR_AUDIT",
                    target_language=target_lang,
                    petitioner_name=petitioner_name,
                    respondent_name=respondent_name
                )

    if "audit_result" in st.session_state:
        render_results_section(st.session_state["audit_result"], "FIR_Audit")
