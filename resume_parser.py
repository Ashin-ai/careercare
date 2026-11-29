"""
Resume / CV parsing
--------------------
Pulls plain text out of an uploaded resume (PDF, Word .docx or .txt) and finds
the skills in it, so the profile form can be filled in automatically.

Skills are found in three passes:
  1. the app's own skill list (career_knowledge.ALL_SKILLS) - these go straight
     into the "Skills you already have" picker
  2. skill phrases the ML model knows (the TF-IDF vocabulary)
  3. common tools and technologies the dataset doesn't cover (Docker, React ...)
Passes 2 and 3 go into the free-text "Other skills" box.

It also makes a light guess at interests from the skills found, which the
student can change before submitting.
"""

import io
import re

import career_knowledge as ck

# Pass 3: popular tools the dataset doesn't cover, with the label to show
EXTRA_TECH = {
    "docker": "Docker", "kubernetes": "Kubernetes", "git": "Git", "github": "GitHub",
    "linux": "Linux", "aws": "AWS", "azure": "Azure", "gcp": "Google Cloud",
    "react": "React", "angular": "Angular", "vue": "Vue.js", "node.js": "Node.js", "nodejs": "Node.js",
    "django": "Django", "flask": "Flask", "fastapi": "FastAPI", "spring boot": "Spring Boot",
    "typescript": "TypeScript", "c#": "C#", "kotlin": "Kotlin", "swift": "Swift", "flutter": "Flutter",
    "dart": "Dart", "go": None, "golang": "Go", "rust": "Rust", "php": "PHP",
    "tensorflow": "TensorFlow", "pytorch": "PyTorch", "keras": "Keras", "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn", "pandas": "pandas", "numpy": "NumPy", "opencv": "OpenCV",
    "nlp": "NLP", "llm": "LLMs", "tableau": "Tableau", "power bi": "Power BI", "excel": "Excel",
    "mongodb": "MongoDB", "mysql": "MySQL", "postgresql": "PostgreSQL", "firebase": "Firebase",
    "figma": "Figma", "adobe xd": "Adobe XD", "photoshop": "Photoshop", "illustrator": "Illustrator",
    "unity": "Unity", "unreal": "Unreal Engine", "arduino": "Arduino", "raspberry pi": "Raspberry Pi",
    "selenium": "Selenium", "postman": "Postman", "jira": "Jira", "spark": "Spark", "hadoop": "Hadoop",
    "airflow": "Airflow", "terraform": "Terraform", "jenkins": "Jenkins", "solidity": "Solidity",
    "wireshark": "Wireshark", "burp suite": "Burp Suite", "metasploit": "Metasploit", "nmap": "Nmap",
}
# Words that are also everyday English get a stricter check (must look like a tool name)
_AMBIGUOUS = {"go", "swift", "spark", "unity", "react", "excel", "rust", "flask"}

# Skill keyword -> interest key, used for a light interest guess
INTEREST_HINTS = {
    "web": "web_apps", "html": "web_apps", "css": "web_apps", "javascript": "web_apps", "react": "web_apps",
    "mobile": "web_apps", "android": "web_apps", "flutter": "web_apps",
    "data analysis": "data", "statistic": "data", "tableau": "data", "power bi": "data", "sql": "data",
    "machine learning": "ai", "deep learning": "ai", "artificial intelligence": "ai", "tensorflow": "ai",
    "pytorch": "ai", "natural language": "language", "nlp": "language", "llm": "language",
    "image processing": "vision", "opencv": "vision", "computer vision": "vision",
    "cyber": "security", "security": "security", "cryptograph": "security", "penetration": "security",
    "ui/ux": "design", "figma": "design", "graphic design": "design", "illustrat": "design",
    "game": "games", "game development": "games", "unreal": "games",
    "robot": "hardware", "internet of things": "hardware", "iot": "hardware", "arduino": "hardware",
    "data structure": "algorithms", "algorithm": "algorithms", "competitive programming": "algorithms",
    "research": "research", "cloud": "infra", "docker": "infra", "kubernetes": "infra", "devops": "infra",
    "testing": "quality", "selenium": "quality", "quality assurance": "quality",
    "blockchain": "fintech", "solidity": "fintech",
}

SUPPORTED_TYPES = ["pdf", "docx", "txt"]
MAX_BYTES = 5 * 1024 * 1024  # 5 MB


class ResumeError(Exception):
    """Raised with a message that is safe to show to the student."""


def extract_text(filename, data):
    """Return the plain text of a resume given its file name and raw bytes."""
    if len(data) > MAX_BYTES:
        raise ResumeError("That file is larger than 5 MB. Please upload a smaller resume.")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    try:
        if ext == "pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(data))
            text = "\n".join((page.extract_text() or "") for page in reader.pages[:10])
        elif ext == "docx":
            from docx import Document
            doc = Document(io.BytesIO(data))
            parts = [p.text for p in doc.paragraphs]
            for table in doc.tables:
                for row in table.rows:
                    parts.extend(cell.text for cell in row.cells)
            text = "\n".join(parts)
        elif ext == "txt":
            text = data.decode("utf-8", errors="ignore")
        else:
            raise ResumeError("Please upload a PDF, Word (.docx) or text (.txt) file.")
    except ResumeError:
        raise
    except Exception as e:
        raise ResumeError(f"Couldn't read that file ({type(e).__name__}). Try saving it as PDF or .docx again.")
    if len(text.strip()) < 30:
        raise ResumeError("No readable text was found. If this is a scanned image, please upload a text-based PDF or .docx.")
    return text


def _contains(text_lower, phrase):
    """Whole-word / whole-phrase match (handles symbols like c++, c#, node.js, ui/ux)."""
    return re.search(r"(?<![\w+#])" + re.escape(phrase.lower()) + r"(?![\w+#])", text_lower) is not None


def extract_skills(uploaded_file, vectorizer=None):
    """
    One-call helper for the app: takes a Streamlit UploadedFile (anything with
    .name and .getvalue()) and returns find_skills()'s dict.
    Raises ResumeError with a user-friendly message for unreadable files.
    """
    return find_skills(extract_text(uploaded_file.name, uploaded_file.getvalue()), vectorizer)


def find_skills(text, vectorizer=None):
    """
    Returns a dict:
        listed     skills from ck.ALL_SKILLS found in the text
        other      other recognised skills / tools (for the free-text box)
        interests  guessed interest keys
    """
    t = " ".join(text.lower().split())

    listed = []
    for skill in ck.ALL_SKILLS:
        variants = [skill]
        if skill == "C/C++":
            variants = ["c++", "c/c++"]
        elif skill == "R":
            variants = ["r programming", "r language", "rstudio", "r studio"]
        elif skill == "Cryptography":
            variants = ["cryptography", "cryptographic"]
        elif skill == "UI/UX Knowledge":
            variants = ["ui/ux", "ux design", "ui design", "user experience"]
        elif skill == "Artificial Intelligence (AI) and Machine Learning":
            variants = ["artificial intelligence"]
        elif skill == "Research on Artificial Intelligence and Machine Learning":
            variants = ["ai research", "machine learning research"]
        elif skill == "Research on Natural Language Processing":
            variants = ["natural language processing"]
        elif skill == "Data Analysis and Visualization":
            variants = ["data analysis", "data visualization", "data visualisation", "data analytics"]
        elif skill == "Problem Solving and Analysis":
            variants = ["problem solving", "problem-solving"]
        elif skill == "Operating Systems and Networking":
            variants = ["operating systems", "computer networks", "networking"]
        elif skill == "Search Engine Optimization (SEO)":
            variants = ["seo", "search engine optimization"]
        elif skill == "Video Editing and Animation":
            variants = ["video editing", "animation"]
        elif skill == "Illustration and Design":
            variants = ["illustration"]
        elif skill == "Mobile App Development":
            variants = ["mobile app", "android development", "app development", "android app"]
        elif skill == "Web Development":
            variants = ["web development", "web developer", "full stack", "full-stack", "frontend", "front-end"]
        elif skill == "Database Development":
            variants = ["database", "dbms"]
        elif skill == "Data Structure":
            variants = ["data structures", "data structure"]
        elif skill == "Internet of Things":
            variants = ["internet of things", "iot"]
        elif skill == "Robotics Knowledge":
            variants = ["robotics"]
        elif skill == "Software Quality Assurance":
            variants = ["quality assurance", "software testing"]
        if any(_contains(t, v) for v in variants):
            listed.append(skill)

    other = []
    listed_lower = {s.lower() for s in listed}
    if vectorizer is not None:
        vocab = sorted({tok.strip() for tok in vectorizer.vocabulary_ if len(tok.strip()) > 4})
        listed_words = [set(re.findall(r"[\w+#/]+", s)) for s in listed_lower]
        for tok in vocab:
            words = set(re.findall(r"[\w+#/]+", tok))
            # skip tokens already covered by a listed skill ("data visualization" vs "data analysis and visualization")
            if tok in listed_lower or any(words <= w or tok in s for w, s in zip(listed_words, listed_lower)):
                continue
            if _contains(t, tok):
                other.append(tok.title())

    for key, label in EXTRA_TECH.items():
        if label is None:
            continue
        if key in _AMBIGUOUS and not re.search(rf"(?:skills|tools|technolog\w*|frameworks?)[^\n.]{{0,200}}\b{re.escape(key)}\b", t):
            continue
        if _contains(t, key) and label.lower() not in listed_lower and label not in other:
            other.append(label)

    # Guess interests from what the resume actually says (not from our skill labels)
    interests = []
    for hint, key in INTEREST_HINTS.items():
        if key in interests:
            continue
        # short/multi-word hints need a whole-word match; longer stems ("statistic", "robot") may prefix-match
        found = _contains(t, hint) if (" " in hint or len(hint) <= 4) else hint in t
        if found:
            interests.append(key)
    if "Unity" in other and "games" not in interests:  # "Unity" only counts once it passed the tool check
        interests.append("games")

    return {"listed": listed, "other": list(dict.fromkeys(other))[:25], "interests": interests[:5]}
