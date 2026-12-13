import io
from datetime import datetime
from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

def generate_court_docx(
    analysis_data,
    court_name: str = "IN THE COURT OF HON'BLE CHIEF JUDICIAL MAGISTRATE",
    petitioner_name: str = "[PETITIONER / COMPLAINANT NAME]",
    respondent_name: str = "STATE OF [STATE NAME] & ORS.",
    fir_number: str = "[FIR NO. / YEAR]",
    police_station: str = "[POLICE STATION NAME]"
) -> io.BytesIO:
    doc = Document()

    # Standard Indian Court Page Margins
    for section in doc.sections:
        section.top_margin = Inches(1.0)
        section.bottom_margin = Inches(1.0)
        section.left_margin = Inches(1.25)
        section.right_margin = Inches(1.0)

    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(12)

    # 1. Court Header
    header = doc.add_paragraph()
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_header = header.add_run(f"{court_name.upper()}\n")
    run_header.bold = True
    run_header.font.size = Pt(14)

    sub_header = doc.add_paragraph()
    sub_header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    if analysis_data.mode == "FIR_AUDIT":
        sub_header.add_run(
            f"APPLICATION U/S 175(3) / 528 BNSS FOR SECTION ALTERATION / BAIL\n"
            f"IN {fir_number}\n"
            f"P.S.: {police_station}"
        ).bold = True
    else:
        sub_header.add_run(
            "CRIMINAL COMPLAINT / APPLICATION U/S 175(3) BNSS\n"
            "CASE NO. _________ OF 2026"
        ).bold = True

    # 2. Party Title Block
    p_parties = doc.add_paragraph()
    p_parties.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_parties.add_run(f"IN THE MATTER OF:\n\n{petitioner_name}\n").bold = True
    p_parties.add_run("... PETITIONER / APPLICANT\n\n")

    p_vs = doc.add_paragraph()
    p_vs.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_vs.add_run("VERSUS").bold = True

    p_resp = doc.add_paragraph()
    p_resp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_resp.add_run(f"{respondent_name}\n").bold = True
    p_resp.add_run("... RESPONDENT / ACCUSED\n")

    # 3. Applicable BNS Sections Table
    doc.add_paragraph().add_run("APPLICABLE BHARATIYA NYAYA SANHITA (BNS) 2023 PROVISIONS:").bold = True
    table = doc.add_table(rows=1, cols=4)
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'BNS Section'
    hdr_cells[1].text = 'Offence Title'
    hdr_cells[2].text = 'Old IPC Mapping'
    hdr_cells[3].text = 'Legal Applicability'

    for cell in hdr_cells:
        for paragraph in cell.paragraphs:
            for run in paragraph.runs:
                run.bold = True

    for sec in analysis_data.applicable_bns_sections:
        row_cells = table.add_row().cells
        row_cells[0].text = f"Sec. {sec.bns_section} BNS"
        row_cells[1].text = sec.title
        row_cells[2].text = sec.ipc_equivalent
        row_cells[3].text = sec.reasoning

    doc.add_paragraph()

    # 4. FIR Audit Observations (Only for FIR_AUDIT mode)
    if analysis_data.mode == "FIR_AUDIT" and analysis_data.fir_audit_findings:
        doc.add_paragraph().add_run("GROUNDS FOR SECTION AUDIT & OBJECTION TO POLICE FIR:").bold = True
        p_audit = doc.add_paragraph(analysis_data.fir_audit_findings)
        p_audit.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # 5. Statement of Facts
    doc.add_paragraph().add_run("MOST RESPECTFULLY SHOWETH:").bold = True
    p_facts = doc.add_paragraph(analysis_data.formal_facts_summary)
    p_facts.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # 6. Prayer Clause
    doc.add_paragraph().add_run("PRAYER:").bold = True
    p_prayer = doc.add_paragraph(analysis_data.relief_sought)
    p_prayer.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    # 7. Verification & Signature Block
    doc.add_paragraph("\n")
    p_footer = doc.add_paragraph()
    p_footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_footer.add_run("PETITIONER / APPLICANT\nTHROUGH COUNSEL\n\nADVOCATE").bold = True

    p_date = doc.add_paragraph()
    p_date.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p_date.add_run(f"PLACE: [CITY]\nDATE: {datetime.now().strftime('%d-%m-%Y')}")

    # Save to memory buffer for Streamlit download
    buffer = io.BytesIO()
    doc.save(buffer)
    buffer.seek(0)
    return buffer
