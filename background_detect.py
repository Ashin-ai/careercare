"""
Detect a student's background from resume text: education level (and whether
the highest degree is still in progress), field of study and experience level.
Used to pre-fill the "About you" part of the profile form after a resume upload.

detect_background(text) -> {"education", "field", "experience", "evidence": [...]}
Any value can be None when the resume doesn't say clearly; the form then keeps
its current value.
"""

import re
from datetime import date

# Degree patterns. Short abbreviations are matched case-sensitively so ordinary
# words ("me", "ma", "be") don't count as degrees.
POSTGRAD = re.compile(
    r"\b(?:MCA|MBA|PGDM|M\.?\s?Tech|M\.\s?E\.|M\.?\s?Sc|M\.\s?Com|MCom|M\.\s?A\.|M\.\s?S\.|MS|Ph\.?\s?D|"
    r"[Mm]aster(?:'s|s)?(?:\s+(?:of|in)\b)?|[Pp]ost\s?-?[Gg]raduat\w*|PG\s+[Dd]iploma)\b"
)
UNDERGRAD = re.compile(
    r"\b(?:BCA|BBA|B\.?\s?Tech|B\.\s?E\.?|B\.?\s?Sc|B\.\s?Com|BCom|B\.\s?A\.|BA\b(?=\s*(?:\(|in\b|-|â€“|â€”))|"
    r"[Bb]achelor(?:'s|s)?(?:\s+(?:of|in)\b)?|[Uu]nder\s?-?[Gg]raduat\w*)"
)
DIPLOMA = re.compile(r"\b(?:[Dd]iploma|[Pp]olytechnic)\b")
SCHOOL = re.compile(r"\b(?:[Hh]igher\s+[Ss]econdary|[Ss]enior\s+[Ss]econdary|12th|XII|HSC|[Pp]lus\s+[Tt]wo|CBSE|ISC)\b")

IN_PROGRESS = re.compile(r"\b(?:expected|pursuing|ongoing|currently|present|till\s+date|to\s+date|"
                         r"appearing|in\s+progress|final[-\s]year|[1-4](?:st|nd|rd|th)\s+year)\b", re.I)
YEAR = re.compile(r"\b(20\d\d)\b")

FIELDS = [  # (form value, keywords) checked in order
    ("Computer Science / IT", r"computer\s+(?:science|applications?|engineering)|information\s+technology|"
                              r"\bMCA\b|\bBCA\b|\bCSE\b|(?-i:\bIT\b)|software\s+engineering|data\s+science|"
                              r"artificial\s+intelligence|generative\s+ai|cyber\s*security"),
    ("Engineering (non-CS)", r"mechanical|civil|electrical|electronics|\bECE\b|\bEEE\b|chemical\s+engineering|"
                             r"aeronautical|automobile\s+engineering|instrumentation"),
    ("Mathematics / Statistics", r"mathematics|statistics|actuarial"),
    ("Commerce / Business", r"commerce|\bB\.?\s?Com\b|\bM\.?\s?Com\b|\bBBA\b|\bMBA\b|business|finance|accounting|economics"),
    ("Natural Sciences", r"physics|chemistry|biology|biotech|zoology|botany|microbiology"),
    ("Arts / Design / Media", r"fine\s+arts|\bBFA\b|design|animation|journalism|mass\s+communication|media"),
    ("Humanities / Social Sciences", r"psychology|sociology|english\s+literature|history|political\s+science|humanities"),
]


def _status(text, matches, other_levels):
    """True if any mention of this degree level looks unfinished (expected / pursuing / future year)."""
    this_year = date.today().year
    for m in matches:
        # look a little before (e.g. "pursuing an MCA") and after, up to the next degree of another level
        nxt = min([o.start() for o in other_levels if o.start() > m.end()] + [m.end() + 220])
        window = text[max(0, m.start() - 60): nxt]
        if IN_PROGRESS.search(window):
            return True
        if any(int(y) > this_year for y in YEAR.findall(text[m.end(): nxt])):
            return True
    return False


def _name(match):
    return re.sub(r"\s+(?:of|in)$", "", match.group(0).strip())


def detect_background(text):
    evidence = []
    pg, ug = list(POSTGRAD.finditer(text)), list(UNDERGRAD.finditer(text))
    dip, school = list(DIPLOMA.finditer(text)), list(SCHOOL.finditer(text))

    education = None
    if pg:
        in_progress = _status(text, pg, ug + dip + school)
        education = "Postgraduate (in progress)" if in_progress else "Postgraduate"
        evidence.append(f"{_name(pg[0])} {'in progress' if in_progress else 'completed'}")
    elif ug:
        in_progress = _status(text, ug, dip + school)
        education = "Undergraduate (in progress)" if in_progress else "Graduate"
        evidence.append(f"{_name(ug[0])} {'in progress' if in_progress else 'completed'}")
    elif dip:
        education = "Diploma"
        evidence.append("diploma")
    elif school:
        education = "High school"
        evidence.append("higher secondary")

    # Field of study: look near the degree mentions first, then the whole resume
    degree_windows = " ".join(text[max(0, m.start() - 20): m.end() + 120] for m in (pg + ug + dip)[:6])
    field = None
    for scope in (degree_windows, text):
        field = next((value for value, pattern in FIELDS if scope and re.search(pattern, scope, re.I)), None)
        if field:
            break

    lower = text.lower()
    if re.search(r"\bintern(?:ship)?\b", lower) or re.search(r"\b(?:professional|work)\s+experience\b", lower):
        experience = "Internship or work experience"
    elif re.search(r"\bprojects?\b", lower):
        experience = "Built personal projects"
    elif re.search(r"\b(?:certificat\w*|course\w*|training)\b", lower):
        experience = "Some coursework / tutorials"
    else:
        experience = None

    return {"education": education, "field": field, "experience": experience, "evidence": evidence}
