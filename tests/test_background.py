"""Resume -> education level / field / experience detection."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import background_detect as bd
import career_knowledge as ck

MCA_IN_PROGRESS = """ASHIN JOSE PRAKASH
IT fresher pursuing an MCA in Generative AI at SRM Institute of Science and Technology, Chennai (2027)
PROFESSIONAL EXPERIENCE
Artificial Intelligence Intern (Online)
EDUCATION
Master of Computer Applications (MCA) - Generative AI Expected 03/2027
SRM Institute of Science and Technology, Chennai, India
Bachelor of Computer Applications (BCA) - Computer Science 03/2025
Chinmaya College of Arts, Commerce and Science, Kochi, India
Higher Secondary Education - Computer Science 01/2022"""


@pytest.mark.parametrize("text, education, field, experience", [
    (MCA_IN_PROGRESS, "Postgraduate (in progress)", "Computer Science / IT", "Internship or work experience"),
    ("Master of Computer Applications (MCA) 2023\nBCA 2021\nProjects: chat app",
     "Postgraduate", "Computer Science / IT", "Built personal projects"),
    ("B.Tech in Mechanical Engineering, 2023 - Present", "Undergraduate (in progress)", "Engineering (non-CS)", None),
    ("Bachelor of Technology (B.Tech), Electronics, 2019-2023", "Graduate", "Engineering (non-CS)", None),
    ("MBA, IIM Kozhikode, 2025-2027\nB.Sc Physics 2024", "Postgraduate (in progress)", "Commerce / Business", None),
    ("B.Com (Hons) 2022. Work Experience: 2 years as an accountant", "Graduate", "Commerce / Business",
     "Internship or work experience"),
    ("Higher Secondary (CBSE) 2025, certifications in Python", "High school", None, "Some coursework / tutorials"),
    ("I like computers", None, None, None),
])
def test_detect_background(text, education, field, experience):
    got = bd.detect_background(text)
    assert (got["education"], got["field"], got["experience"]) == (education, field, experience)


def test_detected_values_are_valid_form_options():
    got = bd.detect_background(MCA_IN_PROGRESS)
    assert got["education"] in ck.EDUCATION_LEVELS
    assert got["field"] in ck.FIELDS_OF_STUDY
    assert got["experience"] in ck.EXPERIENCE_LEVELS


def test_real_pdf_through_resume_parser():
    """A PDF resume with an MCA finishing in a future year is detected as postgraduate in progress."""
    resume_parser = pytest.importorskip("resume_parser")
    from fpdf import FPDF
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in MCA_IN_PROGRESS.splitlines():
        pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT")
    text = resume_parser.extract_text("resume.pdf", bytes(pdf.output()))
    assert bd.detect_background(text)["education"] == "Postgraduate (in progress)"
