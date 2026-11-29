"""
Career knowledge base
----------------------
Everything the app needs beyond the trained model:

  * the options shown on the student profile form (skills, interests,
    subjects, work-style traits, priorities, background)
  * a catalog of SPECIFIC job roles, each mapped to one of the six broad
    career classes the Random Forest predicts, with the profile it suits
    and a phased learning roadmap

The ML model only knows six broad classes; this catalog is what lets the app
narrow a prediction like "Data Science" down to "Data Engineer" for a
particular student, and gives the offline roadmap real, role-specific content.

Roadmap phase "weeks" assume ~10 study hours per week for a student with some
coursework; recommender.plan_timeline() rescales them per student.
"""

# ---------------------------------------------------------------
# Broad classes predicted by the model (same order as LabelEncoder)
# ---------------------------------------------------------------
CAREER_CLASSES = [
    "Artificial Intelligence",
    "Data Science",
    "Development",
    "Security",
    "Software Development and Engineering",
    "User Experience (UX) and User Interface (UI) Design",
]

# Fixed categorical order (validated CVD-safe palette, slots 1-6)
CLASS_COLORS = {
    "Artificial Intelligence": "#2a78d6",
    "Data Science": "#eb6834",
    "Development": "#1baf7a",
    "Security": "#eda100",
    "Software Development and Engineering": "#e87ba4",
    "User Experience (UX) and User Interface (UI) Design": "#008300",
}

CLASS_SHORT = {
    "Artificial Intelligence": "AI",
    "Data Science": "Data Science",
    "Development": "Development",
    "Security": "Security",
    "Software Development and Engineering": "Software Eng.",
    "User Experience (UX) and User Interface (UI) Design": "UX/UI Design",
}

# ---------------------------------------------------------------
# Profile form options
# ---------------------------------------------------------------
# Skill labels use the dataset's own spellings so the model recognises them.
SKILL_GROUPS = {
    "Programming & web": [
        "Python", "Java", "JavaScript", "C/C++", "R", "SQL", "HTML", "CSS",
        "Web Development", "Mobile App Development", "Game Development",
        "API Knowledge", "Data Structure", "System Design",
    ],
    "Data & AI": [
        "Data Analysis and Visualization", "Statistical Analysis", "Statistics",
        "Machine Learning", "Deep Learning",
        "Artificial Intelligence (AI) and Machine Learning",
        "Research on Artificial Intelligence and Machine Learning",
        "Research on Natural Language Processing", "Feature Engineering",
        "Image Processing", "Data Engineering", "Big Data Technologies",
        "Database Development",
    ],
    "Infrastructure & security": [
        "Cybersecurity", "Network Security", "Cryptography",
        "Operating Systems and Networking", "Network Topologies",
        "Cloud Computing", "Blockchain", "Internet of Things",
        "Robotics Knowledge",
    ],
    "Testing & quality": [
        "API Testing", "Software Quality Assurance", "Software Quality Testing",
        "Performance Testing",
    ],
    "Design & media": [
        "UI/UX Knowledge", "Graphic Design", "Illustration and Design",
        "Video Editing and Animation", "Photography", "Responsive Design",
        "Search Engine Optimization (SEO)", "Social Media Management",
    ],
    "Soft skills": [
        "Problem Solving and Analysis", "Critical Thinking", "Communication",
        "Interpersonal Skills", "Project Management", "Leadership",
        "Teamwork", "Adaptability",
    ],
}
ALL_SKILLS = [s for group in SKILL_GROUPS.values() for s in group]

INTERESTS = {
    "web_apps": "Building websites & apps",
    "data": "Analysing data & finding patterns",
    "ai": "Teaching machines to learn (AI/ML)",
    "language": "Chatbots, language & text AI",
    "vision": "Images, video & computer vision",
    "security": "Protecting systems & ethical hacking",
    "design": "Designing interfaces & visuals",
    "games": "Making games & interactive worlds",
    "hardware": "Robots, IoT & hardware",
    "algorithms": "Puzzles, logic & algorithms",
    "research": "Research & experiments",
    "infra": "Cloud, servers & automation",
    "quality": "Testing & finding bugs",
    "people": "Understanding people & behaviour",
    "fintech": "Blockchain, crypto & fintech",
    "storytelling": "Storytelling & explaining with visuals",
}

SUBJECTS = [
    "Mathematics", "Statistics", "Computer Science / Programming",
    "Physics / Electronics", "Business / Economics", "Psychology",
    "Art / Design", "English / Communication", "Biology / Life Sciences",
]

EDUCATION_LEVELS = [
    "High school", "Diploma", "Undergraduate (in progress)", "Graduate",
    "Postgraduate (in progress)", "Postgraduate", "Working professional / career switcher",
]
DEFAULT_EDUCATION = "Undergraduate (in progress)"

# Field of study -> subjects it implies (added to the student's favourites)
FIELDS_OF_STUDY = {
    "Computer Science / IT": ["Computer Science / Programming", "Mathematics"],
    "Engineering (non-CS)": ["Physics / Electronics", "Mathematics"],
    "Mathematics / Statistics": ["Mathematics", "Statistics"],
    "Natural Sciences": ["Physics / Electronics", "Biology / Life Sciences"],
    "Commerce / Business": ["Business / Economics"],
    "Arts / Design / Media": ["Art / Design"],
    "Humanities / Social Sciences": ["Psychology", "English / Communication"],
    "Other": [],
}

EXPERIENCE_LEVELS = {
    "Complete beginner": 1.25,
    "Some coursework / tutorials": 1.0,
    "Built personal projects": 0.85,
    "Internship or work experience": 0.7,
}

# Work-style traits, rated 1-5 by the student and pre-set per role
TRAITS = {
    "coding": ("Enjoy writing code", "Not for me", "Love it"),
    "math": ("Comfort with maths & statistics", "Avoid it", "Very comfortable"),
    "creativity": ("Creative / visual work", "Rarely", "All the time"),
    "people": ("Working with people & communicating", "Prefer solo", "Energised by it"),
    "detail": ("Careful, detail-oriented work", "Big picture", "Very meticulous"),
}

PRIORITIES = [
    "High salary", "Job stability", "Creative freedom", "Social impact",
    "Remote-friendly work", "Research & innovation", "Fast entry into a job",
]

TIMELINES = {"3 months": 13, "6 months": 26, "9 months": 39, "12 months": 52, "18+ months": 78}

# ---------------------------------------------------------------
# Specific role catalog
# ---------------------------------------------------------------
# match: lowercase terms searched for in the student's skills
# traits: coding, math, creativity, people, detail (1-5)
ROLES = [
    # ---------------- Artificial Intelligence ----------------
    {
        "name": "Machine Learning Engineer",
        "career": "Artificial Intelligence",
        "summary": "Builds, trains and deploys ML models that power products.",
        "interests": ["ai", "data", "algorithms", "research"],
        "subjects": ["Mathematics", "Statistics", "Computer Science / Programming"],
        "traits": {"coding": 5, "math": 5, "creativity": 2, "people": 2, "detail": 4},
        "priorities": ["High salary", "Research & innovation", "Remote-friendly work"],
        "match": ["python", "machine learning", "deep learning", "statistic", "feature engineering", "artificial intelligence", "data structure"],
        "phases": [
            {"title": "Foundations", "weeks": 6, "skills": ["Python", "Linear algebra & probability", "NumPy & pandas"], "milestone": "Clean and explore a real dataset in a notebook"},
            {"title": "Core machine learning", "weeks": 8, "skills": ["Machine Learning", "scikit-learn", "Model evaluation"], "milestone": "Train and tune 3 models on one problem and compare them"},
            {"title": "Deep learning", "weeks": 8, "skills": ["Deep Learning", "PyTorch", "Neural network training"], "milestone": "Fine-tune a pretrained network on your own data"},
            {"title": "MLOps & deployment", "weeks": 6, "skills": ["Git", "Docker", "Model serving (FastAPI)"], "milestone": "Deploy a model behind an API with monitoring"},
            {"title": "Portfolio & job prep", "weeks": 4, "skills": ["System design for ML", "Communication"], "milestone": "2 polished portfolio projects + 5 mock interviews"},
        ],
        "projects": [
            "Churn or price prediction model deployed as a web API",
            "Image classifier fine-tuned with transfer learning, with a demo app",
            "End-to-end ML pipeline with experiment tracking and automated retraining",
        ],
        "interview": [
            "Explain the bias-variance trade-off and how you diagnose it.",
            "How do you handle a heavily imbalanced dataset?",
            "When would you choose gradient boosting over a neural network?",
            "How would you detect and respond to data drift in production?",
            "Walk through how backpropagation updates the weights.",
        ],
    },
    {
        "name": "NLP / Generative AI Engineer",
        "career": "Artificial Intelligence",
        "summary": "Builds chatbots, search and text features using language models.",
        "interests": ["ai", "language", "research", "web_apps"],
        "subjects": ["Computer Science / Programming", "English / Communication", "Mathematics"],
        "traits": {"coding": 5, "math": 4, "creativity": 3, "people": 3, "detail": 4},
        "priorities": ["Research & innovation", "High salary", "Remote-friendly work"],
        "match": ["python", "natural language", "nlp", "deep learning", "machine learning", "api", "research on artificial"],
        "phases": [
            {"title": "Foundations", "weeks": 5, "skills": ["Python", "Text processing & regex", "Probability basics"], "milestone": "Build a keyword-based text classifier"},
            {"title": "Classical NLP & ML", "weeks": 6, "skills": ["Machine Learning", "Tokenisation & embeddings", "Text classification"], "milestone": "Sentiment model with a proper evaluation report"},
            {"title": "Transformers & LLMs", "weeks": 8, "skills": ["Deep Learning", "Transformers", "Prompt engineering", "LLM APIs"], "milestone": "Fine-tune or prompt an LLM for a narrow task"},
            {"title": "LLM applications", "weeks": 6, "skills": ["Retrieval-augmented generation", "Vector databases", "Evaluation of LLM output"], "milestone": "Ship a RAG chatbot over your own documents"},
            {"title": "Portfolio & job prep", "weeks": 4, "skills": ["Communication", "System design for AI apps"], "milestone": "Write up 2 projects with evals and costs"},
        ],
        "projects": [
            "Question-answering chatbot over course notes using retrieval-augmented generation",
            "Resume/job-description matcher using embeddings",
            "Automatic meeting-notes summariser with an evaluation set",
        ],
        "interview": [
            "How does self-attention work in a transformer?",
            "What causes LLM hallucinations and how do you reduce them?",
            "How would you evaluate a chatbot's answer quality?",
            "Compare fine-tuning with retrieval-augmented generation.",
            "How do you keep token costs and latency under control?",
        ],
    },
    {
        "name": "Computer Vision & Robotics Engineer",
        "career": "Artificial Intelligence",
        "summary": "Teaches machines to see and act: perception, robotics and edge AI.",
        "interests": ["ai", "vision", "hardware", "research"],
        "subjects": ["Mathematics", "Physics / Electronics", "Computer Science / Programming"],
        "traits": {"coding": 5, "math": 5, "creativity": 3, "people": 2, "detail": 5},
        "priorities": ["Research & innovation", "High salary"],
        "match": ["python", "c/c++", "image processing", "robotics", "deep learning", "internet of things", "machine learning"],
        "phases": [
            {"title": "Foundations", "weeks": 6, "skills": ["Python", "C/C++", "Linear algebra"], "milestone": "Implement image filters from scratch"},
            {"title": "Image processing", "weeks": 6, "skills": ["Image Processing", "OpenCV", "Camera geometry"], "milestone": "Real-time object tracker from a webcam"},
            {"title": "Deep vision models", "weeks": 8, "skills": ["Deep Learning", "CNNs & detection models", "Data labelling"], "milestone": "Train a custom object detector"},
            {"title": "Robotics & edge", "weeks": 7, "skills": ["Robotics Knowledge", "ROS", "Edge deployment"], "milestone": "Run a vision model on a Raspberry Pi / Jetson"},
            {"title": "Portfolio & job prep", "weeks": 4, "skills": ["Technical writing", "Communication"], "milestone": "Demo video + write-up for 2 projects"},
        ],
        "projects": [
            "Line-following or obstacle-avoiding robot with a camera",
            "Custom object detector for a campus problem (e.g. parking spots)",
            "Gesture-controlled app using pose estimation",
        ],
        "interview": [
            "How does a convolution layer extract features?",
            "Explain intersection-over-union and non-max suppression.",
            "How would you make a model run in real time on a small device?",
            "What is camera calibration and why does it matter?",
            "How do you collect and label a dataset efficiently?",
        ],
    },
    # ---------------- Data Science ----------------
    {
        "name": "Data Analyst",
        "career": "Data Science",
        "summary": "Turns business data into dashboards, insights and decisions.",
        "interests": ["data", "storytelling", "people"],
        "subjects": ["Statistics", "Business / Economics", "Mathematics"],
        "traits": {"coding": 3, "math": 4, "creativity": 3, "people": 4, "detail": 4},
        "priorities": ["Fast entry into a job", "Job stability", "Remote-friendly work"],
        "match": ["sql", "data analysis", "visuali", "statistic", "excel", "python", "communication"],
        "phases": [
            {"title": "Spreadsheets & SQL", "weeks": 4, "skills": ["Excel / Google Sheets", "SQL", "Data cleaning"], "milestone": "Answer 20 business questions with SQL"},
            {"title": "Statistics for analysis", "weeks": 4, "skills": ["Statistical Analysis", "A/B testing", "Descriptive statistics"], "milestone": "Analyse an A/B test and write a recommendation"},
            {"title": "Visualisation & BI", "weeks": 5, "skills": ["Data Analysis and Visualization", "Power BI / Tableau", "Dashboard design"], "milestone": "Publish an interactive dashboard"},
            {"title": "Python for analysis", "weeks": 5, "skills": ["Python", "pandas", "Automated reporting"], "milestone": "Automate a weekly report end to end"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Communication", "Data storytelling"], "milestone": "3 case studies with clear business impact"},
        ],
        "projects": [
            "Sales dashboard with KPIs, trends and drill-downs",
            "Customer segmentation analysis with actionable recommendations",
            "A/B test analysis of a website change, written as a memo",
        ],
        "interview": [
            "Write a SQL query to find the top 3 products per region.",
            "How would you explain a p-value to a non-technical manager?",
            "A key metric dropped 15% overnight. How do you investigate?",
            "What makes a dashboard useful rather than decorative?",
            "How do you deal with missing or inconsistent data?",
        ],
    },
    {
        "name": "Data Scientist",
        "career": "Data Science",
        "summary": "Uses statistics and ML to predict outcomes and answer open questions.",
        "interests": ["data", "ai", "research", "algorithms"],
        "subjects": ["Statistics", "Mathematics", "Computer Science / Programming"],
        "traits": {"coding": 4, "math": 5, "creativity": 3, "people": 3, "detail": 4},
        "priorities": ["High salary", "Research & innovation", "Social impact"],
        "match": ["python", "statistic", "machine learning", "data analysis", "feature engineering", "sql", "data science"],
        "phases": [
            {"title": "Foundations", "weeks": 5, "skills": ["Python", "SQL", "Probability & statistics"], "milestone": "Exploratory analysis of a public dataset"},
            {"title": "Statistical modelling", "weeks": 6, "skills": ["Statistical Analysis", "Regression", "Hypothesis testing"], "milestone": "Explain a regression model's results to a stakeholder"},
            {"title": "Machine learning", "weeks": 7, "skills": ["Machine Learning", "Feature Engineering", "Model validation"], "milestone": "Kaggle-style project with a strong validation strategy"},
            {"title": "Communicating results", "weeks": 4, "skills": ["Data Analysis and Visualization", "Data storytelling"], "milestone": "Present findings in a 5-minute talk"},
            {"title": "Portfolio & job prep", "weeks": 4, "skills": ["Experiment design", "Communication"], "milestone": "2 end-to-end projects on GitHub + mock interviews"},
        ],
        "projects": [
            "Predict student performance from study habits and explain the drivers",
            "Demand forecasting for a local business using time series",
            "Fake-review detector with an explanation of model decisions",
        ],
        "interview": [
            "How do you choose the right evaluation metric for a model?",
            "Explain cross-validation and when it can mislead you.",
            "How would you design an experiment to test a new feature?",
            "What is regularisation and why does it help?",
            "Tell me about a time data contradicted your intuition.",
        ],
    },
    {
        "name": "Data Engineer",
        "career": "Data Science",
        "summary": "Builds the pipelines and warehouses that move and store data reliably.",
        "interests": ["data", "infra", "algorithms"],
        "subjects": ["Computer Science / Programming", "Mathematics"],
        "traits": {"coding": 5, "math": 3, "creativity": 2, "people": 2, "detail": 5},
        "priorities": ["High salary", "Job stability", "Remote-friendly work"],
        "match": ["sql", "python", "data engineering", "big data", "database", "cloud", "system design"],
        "phases": [
            {"title": "Foundations", "weeks": 5, "skills": ["Python", "SQL", "Linux command line"], "milestone": "Script that loads CSVs into a database"},
            {"title": "Databases & modelling", "weeks": 5, "skills": ["Database Development", "Data modelling", "Data warehousing"], "milestone": "Design a star schema for a sample business"},
            {"title": "Pipelines & orchestration", "weeks": 6, "skills": ["ETL / ELT", "Airflow", "dbt"], "milestone": "Scheduled pipeline with tests and alerts"},
            {"title": "Big data & cloud", "weeks": 7, "skills": ["Big Data Technologies", "Spark", "Cloud Computing"], "milestone": "Process a multi-GB dataset on the cloud"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["System Design", "Communication"], "milestone": "Architecture diagram + write-up of your pipeline"},
        ],
        "projects": [
            "Daily pipeline pulling public API data into a cloud warehouse",
            "Streaming pipeline for real-time events (e.g. Kafka + Spark)",
            "Data-quality checker that alerts on broken or late data",
        ],
        "interview": [
            "Explain the difference between ETL and ELT.",
            "How do you make a pipeline idempotent?",
            "Design a schema for an e-commerce analytics warehouse.",
            "How would you handle late-arriving or duplicate data?",
            "When is a data lake a better fit than a warehouse?",
        ],
    },
    # ---------------- Development ----------------
    {
        "name": "Frontend / Full-Stack Web Developer",
        "career": "Development",
        "summary": "Builds the websites and web apps people use every day.",
        "interests": ["web_apps", "design", "algorithms"],
        "subjects": ["Computer Science / Programming", "Art / Design"],
        "traits": {"coding": 5, "math": 2, "creativity": 4, "people": 3, "detail": 4},
        "priorities": ["Fast entry into a job", "Remote-friendly work", "Creative freedom"],
        "match": ["html", "css", "javascript", "web development", "web based", "responsive", "api", "database"],
        "phases": [
            {"title": "Web basics", "weeks": 4, "skills": ["HTML", "CSS", "Responsive Design"], "milestone": "Personal portfolio site, mobile friendly"},
            {"title": "JavaScript", "weeks": 6, "skills": ["JavaScript", "DOM & events", "Fetch / APIs"], "milestone": "Interactive app using a public API"},
            {"title": "Frameworks", "weeks": 6, "skills": ["React", "State management", "Component design"], "milestone": "Multi-page React app with routing"},
            {"title": "Back end & databases", "weeks": 6, "skills": ["Node.js / Express", "Database Development", "Authentication"], "milestone": "Full-stack app with login and a database"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Git", "Deployment", "Communication"], "milestone": "3 deployed projects + LeetCode-easy practice"},
        ],
        "projects": [
            "Student event board with login, posts and comments",
            "Budget tracker with charts and local/offline storage",
            "Clone of a popular site's core feature (e.g. a to-do or chat app)",
        ],
        "interview": [
            "What happens between typing a URL and seeing the page?",
            "Explain the difference between let, const and var.",
            "How does React decide when to re-render?",
            "How would you make a slow page load faster?",
            "What is CORS and why does it exist?",
        ],
    },
    {
        "name": "Mobile App Developer",
        "career": "Development",
        "summary": "Designs and builds Android / iOS apps.",
        "interests": ["web_apps", "design", "games"],
        "subjects": ["Computer Science / Programming", "Art / Design"],
        "traits": {"coding": 5, "math": 2, "creativity": 4, "people": 3, "detail": 4},
        "priorities": ["Creative freedom", "Remote-friendly work", "High salary"],
        "match": ["mobile app", "android", "java", "kotlin", "swift", "flutter", "api", "ui/ux"],
        "phases": [
            {"title": "Programming basics", "weeks": 5, "skills": ["Java / Kotlin or Dart", "OOP", "Git"], "milestone": "Console app using classes and collections"},
            {"title": "First apps", "weeks": 6, "skills": ["Mobile App Development", "Layouts & navigation", "UI/UX Knowledge"], "milestone": "Publish a simple app to a test device"},
            {"title": "Data & APIs", "weeks": 6, "skills": ["REST APIs", "Local storage", "Firebase"], "milestone": "App that syncs data with the cloud"},
            {"title": "Quality & publishing", "weeks": 5, "skills": ["App testing", "Performance", "Play Store / App Store release"], "milestone": "Release an app publicly"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Communication", "System Design"], "milestone": "2 published apps + case studies"},
        ],
        "projects": [
            "Campus navigation or timetable app",
            "Habit tracker with notifications and charts",
            "Expense-splitting app for friends with cloud sync",
        ],
        "interview": [
            "Explain the Android activity (or Flutter widget) lifecycle.",
            "How do you keep the UI responsive during network calls?",
            "How would you store data offline and sync later?",
            "How do you test a mobile app across screen sizes?",
            "What affects app startup time?",
        ],
    },
    {
        "name": "Game Developer",
        "career": "Development",
        "summary": "Creates games and interactive experiences, including AR/VR.",
        "interests": ["games", "design", "algorithms", "storytelling"],
        "subjects": ["Computer Science / Programming", "Mathematics", "Art / Design", "Physics / Electronics"],
        "traits": {"coding": 5, "math": 4, "creativity": 5, "people": 3, "detail": 3},
        "priorities": ["Creative freedom", "Research & innovation"],
        "match": ["game", "c/c++", "c#", "unity", "unreal", "virtual reality", "animation"],
        "phases": [
            {"title": "Programming basics", "weeks": 5, "skills": ["C# or C++", "OOP", "Vectors & game maths"], "milestone": "Text adventure or Pong clone"},
            {"title": "Game engine", "weeks": 7, "skills": ["Unity or Unreal", "Physics & collisions", "Game Development"], "milestone": "Complete a small 2D platformer"},
            {"title": "Game design & art", "weeks": 5, "skills": ["Level design", "Illustration and Design", "Animation"], "milestone": "Playtest with 5 people and iterate"},
            {"title": "Advanced topics", "weeks": 6, "skills": ["Game AI", "Multiplayer basics", "AR/VR"], "milestone": "3D game with enemies that use AI"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Game jams", "Communication"], "milestone": "Enter a game jam + publish on itch.io"},
        ],
        "projects": [
            "2D platformer with 3 levels and a boss",
            "Puzzle game with procedurally generated levels",
            "Simple VR/AR experience for a campus tour",
        ],
        "interview": [
            "Explain the game loop and delta time.",
            "How would you implement enemy path-finding?",
            "How do you find and fix frame-rate drops?",
            "Describe a game mechanic you designed and how you tuned it.",
            "How do you structure code in a growing game project?",
        ],
    },
    {
        "name": "Blockchain Developer",
        "career": "Development",
        "summary": "Builds smart contracts and decentralised applications.",
        "interests": ["fintech", "security", "web_apps", "algorithms"],
        "subjects": ["Computer Science / Programming", "Mathematics", "Business / Economics"],
        "traits": {"coding": 5, "math": 4, "creativity": 3, "people": 2, "detail": 5},
        "priorities": ["Research & innovation", "Remote-friendly work", "High salary"],
        "match": ["blockchain", "block chain", "cryptograph", "javascript", "web development", "security"],
        "phases": [
            {"title": "Foundations", "weeks": 5, "skills": ["JavaScript", "Web Development", "Git"], "milestone": "Small web app with a back end"},
            {"title": "Blockchain concepts", "weeks": 4, "skills": ["Blockchain", "Cryptography", "Consensus & wallets"], "milestone": "Explain and diagram how a transaction is confirmed"},
            {"title": "Smart contracts", "weeks": 7, "skills": ["Solidity", "Hardhat / Foundry", "Contract testing"], "milestone": "Deploy a tested contract to a testnet"},
            {"title": "dApps & security", "weeks": 6, "skills": ["ethers.js", "Smart-contract security", "Gas optimisation"], "milestone": "Full dApp with a front end"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Audit reports", "Communication"], "milestone": "Open-source contribution or audit write-up"},
        ],
        "projects": [
            "Voting dApp for a student club",
            "NFT certificate issuer for course completion",
            "Crowdfunding contract with refunds and tests",
        ],
        "interview": [
            "What is a re-entrancy attack and how do you prevent it?",
            "How does proof-of-stake differ from proof-of-work?",
            "Why are smart contracts hard to upgrade?",
            "How do you reduce gas costs?",
            "When is a blockchain the wrong tool?",
        ],
    },
    # ---------------- Security ----------------
    {
        "name": "SOC / Security Analyst",
        "career": "Security",
        "summary": "Monitors systems, investigates alerts and responds to incidents.",
        "interests": ["security", "infra", "data"],
        "subjects": ["Computer Science / Programming", "Physics / Electronics"],
        "traits": {"coding": 3, "math": 2, "creativity": 2, "people": 3, "detail": 5},
        "priorities": ["Job stability", "Fast entry into a job", "Social impact"],
        "match": ["cybersecurity", "cyber security", "network security", "operating system", "networking", "linux", "security"],
        "phases": [
            {"title": "IT & networking", "weeks": 5, "skills": ["Operating Systems and Networking", "Linux", "TCP/IP & DNS"], "milestone": "Set up and secure a home lab network"},
            {"title": "Security fundamentals", "weeks": 5, "skills": ["Cybersecurity", "Network Security", "Common attacks (OWASP, phishing)"], "milestone": "Pass a Security+ style practice exam"},
            {"title": "Monitoring & detection", "weeks": 6, "skills": ["SIEM (Splunk / Wazuh)", "Log analysis", "Threat intelligence"], "milestone": "Write 5 detection rules for simulated attacks"},
            {"title": "Incident response", "weeks": 5, "skills": ["Incident response process", "Python scripting", "Forensics basics"], "milestone": "Complete 10 blue-team labs (e.g. TryHackMe)"},
            {"title": "Certification & job prep", "weeks": 4, "skills": ["Report writing", "Communication"], "milestone": "Earn an entry certification + incident report samples"},
        ],
        "projects": [
            "Home SOC lab with a SIEM collecting logs from 3 machines",
            "Phishing email analyser that flags suspicious features",
            "Incident report for a simulated ransomware attack",
        ],
        "interview": [
            "Walk me through how you would triage a suspicious login alert.",
            "What is the difference between IDS and IPS?",
            "Explain the CIA triad with examples.",
            "Which logs would you check to investigate malware on a host?",
            "How do you stay current on new threats?",
        ],
    },
    {
        "name": "Penetration Tester (Ethical Hacker)",
        "career": "Security",
        "summary": "Legally attacks systems to find weaknesses before criminals do.",
        "interests": ["security", "algorithms", "quality"],
        "subjects": ["Computer Science / Programming"],
        "traits": {"coding": 4, "math": 3, "creativity": 4, "people": 2, "detail": 5},
        "priorities": ["High salary", "Creative freedom"],
        "match": ["cybersecurity", "cyber security", "network security", "cryptograph", "python", "linux", "web development", "research on cyber"],
        "phases": [
            {"title": "Foundations", "weeks": 5, "skills": ["Linux", "Operating Systems and Networking", "Python"], "milestone": "Automate a network scan with a Python script"},
            {"title": "Web & network attacks", "weeks": 7, "skills": ["Web app vulnerabilities", "Burp Suite", "Nmap & Metasploit"], "milestone": "Solve 20 beginner CTF / lab machines"},
            {"title": "Deeper exploitation", "weeks": 7, "skills": ["Privilege escalation", "Active Directory attacks", "Cryptography"], "milestone": "Root 10 intermediate lab machines"},
            {"title": "Reporting", "weeks": 3, "skills": ["Pentest report writing", "Risk rating"], "milestone": "Professional report for a lab engagement"},
            {"title": "Certification & job prep", "weeks": 5, "skills": ["eJPT / OSCP prep", "Communication"], "milestone": "Earn an entry pentest certification"},
        ],
        "projects": [
            "Vulnerable web app you build, then exploit and fix",
            "Write-ups for 10 CTF challenges on a blog",
            "Automated recon tool for authorised targets",
        ],
        "interview": [
            "Explain SQL injection and how to fix it properly.",
            "How would you escalate privileges on a Linux box?",
            "What is the difference between a vulnerability scan and a pentest?",
            "How do you scope an engagement and stay within the rules?",
            "Describe your favourite CTF challenge and how you solved it.",
        ],
    },
    {
        "name": "Cloud & Network Security Engineer",
        "career": "Security",
        "summary": "Designs secure networks and cloud environments.",
        "interests": ["security", "infra"],
        "subjects": ["Computer Science / Programming", "Physics / Electronics"],
        "traits": {"coding": 4, "math": 3, "creativity": 2, "people": 3, "detail": 5},
        "priorities": ["High salary", "Job stability", "Remote-friendly work"],
        "match": ["network security", "cloud", "networking", "network topolog", "cybersecurity", "system design", "operating system"],
        "phases": [
            {"title": "Networking", "weeks": 5, "skills": ["Network Topologies", "Routing & firewalls", "Operating Systems and Networking"], "milestone": "Design a segmented network in a simulator"},
            {"title": "Cloud fundamentals", "weeks": 6, "skills": ["Cloud Computing", "AWS / Azure core services", "Identity & access management"], "milestone": "Cloud practitioner-level certification"},
            {"title": "Securing the cloud", "weeks": 6, "skills": ["Network Security", "Encryption & key management", "Security monitoring"], "milestone": "Harden a cloud account against a benchmark"},
            {"title": "Automation", "weeks": 5, "skills": ["Python", "Infrastructure as code (Terraform)", "Policy as code"], "milestone": "Deploy secure infrastructure with Terraform"},
            {"title": "Certification & job prep", "weeks": 4, "skills": ["System Design", "Communication"], "milestone": "Security architecture write-up + certification"},
        ],
        "projects": [
            "Secure three-tier web architecture on AWS with Terraform",
            "Automated cloud misconfiguration scanner",
            "VPN and firewall lab with documented rules",
        ],
        "interview": [
            "How would you secure a public S3 bucket incident?",
            "Explain the shared responsibility model.",
            "Design network segmentation for a small company.",
            "What is zero trust in practice?",
            "How do you manage secrets in infrastructure code?",
        ],
    },
    # ---------------- Software Development and Engineering ----------------
    {
        "name": "Software Engineer (Backend)",
        "career": "Software Development and Engineering",
        "summary": "Designs and builds the services, APIs and systems behind products.",
        "interests": ["algorithms", "web_apps", "infra"],
        "subjects": ["Computer Science / Programming", "Mathematics"],
        "traits": {"coding": 5, "math": 3, "creativity": 3, "people": 3, "detail": 4},
        "priorities": ["High salary", "Job stability", "Remote-friendly work"],
        "match": ["python", "java", "c/c++", "data structure", "system design", "database", "api", "software development"],
        "phases": [
            {"title": "Programming foundations", "weeks": 6, "skills": ["Java or Python", "OOP", "Git"], "milestone": "Well-structured CLI app with unit tests"},
            {"title": "Data structures & algorithms", "weeks": 8, "skills": ["Data Structure", "Algorithms", "Complexity analysis"], "milestone": "Solve 100 LeetCode problems (easy/medium)"},
            {"title": "Back-end development", "weeks": 6, "skills": ["REST APIs", "Database Development", "Authentication"], "milestone": "Deployed API with a database and tests"},
            {"title": "Systems & scale", "weeks": 5, "skills": ["System Design", "Caching & queues", "Docker"], "milestone": "Design doc for a URL shortener at scale"},
            {"title": "Portfolio & job prep", "weeks": 4, "skills": ["Mock interviews", "Communication"], "milestone": "2 strong projects + 10 mock interviews"},
        ],
        "projects": [
            "URL shortener with analytics, caching and rate limiting",
            "Library/course management API with role-based access",
            "Real-time chat service using WebSockets",
        ],
        "interview": [
            "Reverse a linked list and explain the complexity.",
            "Design a rate limiter for a public API.",
            "SQL vs NoSQL: how do you choose?",
            "How would you debug a slow API endpoint?",
            "Tell me about a bug you were proud to fix.",
        ],
    },
    {
        "name": "QA / Test Automation Engineer",
        "career": "Software Development and Engineering",
        "summary": "Makes sure software works through manual and automated testing.",
        "interests": ["quality", "algorithms", "web_apps"],
        "subjects": ["Computer Science / Programming"],
        "traits": {"coding": 3, "math": 2, "creativity": 2, "people": 3, "detail": 5},
        "priorities": ["Fast entry into a job", "Job stability", "Remote-friendly work"],
        "match": ["api testing", "software quality", "testing", "performance testing", "python", "java", "selenium"],
        "phases": [
            {"title": "Testing fundamentals", "weeks": 4, "skills": ["Software Quality Assurance", "Test case design", "Bug reporting"], "milestone": "Test plan + 30 test cases for a real website"},
            {"title": "Programming for testers", "weeks": 5, "skills": ["Python or Java", "Git", "Unit testing"], "milestone": "Unit test suite for a small library"},
            {"title": "UI & API automation", "weeks": 6, "skills": ["Selenium / Playwright", "API Testing", "Postman"], "milestone": "Automated regression suite for a web app"},
            {"title": "Performance & CI", "weeks": 5, "skills": ["Performance Testing", "CI pipelines", "Test reporting"], "milestone": "Tests running automatically on every commit"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["ISTQB concepts", "Communication"], "milestone": "Public test-automation framework on GitHub"},
        ],
        "projects": [
            "Playwright test framework for an e-commerce demo site",
            "API test suite with data-driven tests and reports",
            "Load test of a sample API with a performance report",
        ],
        "interview": [
            "How do you decide what to automate and what to test manually?",
            "Write test cases for a login page.",
            "How do you deal with flaky tests?",
            "Explain the test pyramid.",
            "How do you report a bug so developers can fix it quickly?",
        ],
    },
    {
        "name": "DevOps / Cloud Engineer",
        "career": "Software Development and Engineering",
        "summary": "Automates building, deploying and running software in the cloud.",
        "interests": ["infra", "algorithms", "quality"],
        "subjects": ["Computer Science / Programming"],
        "traits": {"coding": 4, "math": 2, "creativity": 2, "people": 3, "detail": 5},
        "priorities": ["High salary", "Job stability", "Remote-friendly work"],
        "match": ["cloud", "operating system", "networking", "linux", "python", "system design", "docker"],
        "phases": [
            {"title": "Linux & networking", "weeks": 5, "skills": ["Linux", "Operating Systems and Networking", "Bash scripting"], "milestone": "Automate server setup with a script"},
            {"title": "Containers", "weeks": 5, "skills": ["Docker", "Git", "Python"], "milestone": "Containerise a multi-service app"},
            {"title": "CI/CD", "weeks": 5, "skills": ["GitHub Actions / Jenkins", "Automated testing", "Release strategies"], "milestone": "Pipeline that tests and deploys on every push"},
            {"title": "Cloud & orchestration", "weeks": 7, "skills": ["Cloud Computing", "Kubernetes", "Terraform"], "milestone": "Deploy to Kubernetes with infrastructure as code"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Monitoring (Prometheus/Grafana)", "Communication"], "milestone": "Cloud certification + documented project"},
        ],
        "projects": [
            "CI/CD pipeline that deploys a web app to the cloud",
            "Kubernetes cluster with monitoring dashboards and alerts",
            "Terraform modules for a reusable cloud environment",
        ],
        "interview": [
            "What happens when you run docker run?",
            "How would you achieve zero-downtime deployments?",
            "Explain the difference between a pod and a deployment.",
            "How do you roll back a bad release?",
            "What would you monitor for a web service and why?",
        ],
    },
    {
        "name": "Embedded & IoT Engineer",
        "career": "Software Development and Engineering",
        "summary": "Programs the devices, sensors and robots connected to the internet.",
        "interests": ["hardware", "algorithms", "infra"],
        "subjects": ["Physics / Electronics", "Computer Science / Programming", "Mathematics"],
        "traits": {"coding": 4, "math": 4, "creativity": 3, "people": 2, "detail": 5},
        "priorities": ["Research & innovation", "Job stability"],
        "match": ["internet of things", "iot", "robotics", "c/c++", "operating system", "networking", "system programming"],
        "phases": [
            {"title": "C & electronics", "weeks": 6, "skills": ["C/C++", "Basic electronics", "Microcontrollers (Arduino)"], "milestone": "Sensor project with an Arduino"},
            {"title": "Embedded systems", "weeks": 6, "skills": ["Interrupts & timers", "Communication buses (I2C/SPI)", "RTOS basics"], "milestone": "Multi-sensor device with an RTOS"},
            {"title": "Connectivity", "weeks": 5, "skills": ["Internet of Things", "MQTT", "Operating Systems and Networking"], "milestone": "Device sending data to a cloud dashboard"},
            {"title": "Robotics & edge", "weeks": 6, "skills": ["Robotics Knowledge", "Raspberry Pi / Linux", "Edge AI basics"], "milestone": "Small robot or smart-home system"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Documentation", "Communication"], "milestone": "Demo videos + schematics for 2 builds"},
        ],
        "projects": [
            "Smart plant-watering system with a web dashboard",
            "Room-occupancy counter using sensors and MQTT",
            "Obstacle-avoiding robot car",
        ],
        "interview": [
            "What is the difference between a microcontroller and a microprocessor?",
            "Explain interrupts and when you would use polling instead.",
            "How do you debug hardware that behaves intermittently?",
            "How would you secure an IoT device?",
            "Compare I2C, SPI and UART.",
        ],
    },
    # ---------------- UX / UI Design ----------------
    {
        "name": "UI / Visual Designer",
        "career": "User Experience (UX) and User Interface (UI) Design",
        "summary": "Crafts the look and feel of apps and websites.",
        "interests": ["design", "storytelling", "web_apps"],
        "subjects": ["Art / Design", "English / Communication"],
        "traits": {"coding": 2, "math": 1, "creativity": 5, "people": 3, "detail": 5},
        "priorities": ["Creative freedom", "Remote-friendly work", "Fast entry into a job"],
        "match": ["ui/ux", "graphic design", "illustration", "responsive", "photography", "video editing", "html", "css"],
        "phases": [
            {"title": "Design fundamentals", "weeks": 4, "skills": ["Graphic Design", "Typography & colour", "Layout & grids"], "milestone": "Redesign 3 posters or screens"},
            {"title": "UI tools", "weeks": 5, "skills": ["Figma", "Components & auto-layout", "Iconography"], "milestone": "High-fidelity mockups of a mobile app"},
            {"title": "Design systems", "weeks": 5, "skills": ["UI/UX Knowledge", "Design systems", "Accessibility"], "milestone": "Mini design system with documented components"},
            {"title": "Interaction & handoff", "weeks": 4, "skills": ["Prototyping & micro-interactions", "HTML", "CSS"], "milestone": "Interactive prototype + developer handoff"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Case-study writing", "Communication"], "milestone": "Portfolio site with 3 case studies"},
        ],
        "projects": [
            "Redesign of your college website with a style guide",
            "Dark/light-mode design system for a fitness app",
            "Animated prototype of an onboarding flow",
        ],
        "interview": [
            "Walk me through a design decision you changed after feedback.",
            "How do you make a design accessible?",
            "What makes a good design system component?",
            "How do you work with developers during handoff?",
            "Critique an app you use every day.",
        ],
    },
    {
        "name": "UX Researcher",
        "career": "User Experience (UX) and User Interface (UI) Design",
        "summary": "Studies users to find out what they need and where products fail them.",
        "interests": ["people", "research", "design", "data"],
        "subjects": ["Psychology", "English / Communication", "Statistics"],
        "traits": {"coding": 1, "math": 3, "creativity": 3, "people": 5, "detail": 4},
        "priorities": ["Social impact", "Creative freedom", "Job stability"],
        "match": ["ui/ux", "communication", "interpersonal", "data analysis", "critical thinking", "research"],
        "phases": [
            {"title": "UX foundations", "weeks": 4, "skills": ["UI/UX Knowledge", "Human-centred design", "Usability heuristics"], "milestone": "Heuristic review of a popular app"},
            {"title": "Research methods", "weeks": 6, "skills": ["User interviews", "Surveys", "Usability testing"], "milestone": "Run 5 interviews and a usability test"},
            {"title": "Synthesis & insight", "weeks": 5, "skills": ["Affinity mapping", "Personas & journey maps", "Data Analysis and Visualization"], "milestone": "Research report with prioritised insights"},
            {"title": "Quantitative UX", "weeks": 4, "skills": ["Statistics", "A/B testing", "Analytics tools"], "milestone": "Analyse product analytics for a user problem"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Storytelling", "Communication"], "milestone": "2 research case studies"},
        ],
        "projects": [
            "Usability study of your university's student portal",
            "Journey map for first-year students' onboarding",
            "Survey + interview study on how students choose careers",
        ],
        "interview": [
            "How do you choose between interviews and a survey?",
            "How do you avoid leading questions?",
            "Tell me about an insight that changed a product decision.",
            "How many participants do you need for a usability test?",
            "How do you convince stakeholders who disagree with your findings?",
        ],
    },
    {
        "name": "Product Designer (UX/UI)",
        "career": "User Experience (UX) and User Interface (UI) Design",
        "summary": "Owns the whole experience, from user problem to polished interface.",
        "interests": ["design", "people", "web_apps", "storytelling"],
        "subjects": ["Art / Design", "Psychology", "Business / Economics"],
        "traits": {"coding": 2, "math": 2, "creativity": 5, "people": 4, "detail": 4},
        "priorities": ["Creative freedom", "High salary", "Social impact"],
        "match": ["ui/ux", "graphic design", "communication", "project management", "illustration", "critical thinking"],
        "phases": [
            {"title": "Design foundations", "weeks": 4, "skills": ["UI/UX Knowledge", "Visual design basics", "Design thinking"], "milestone": "Solve a small everyday problem end to end"},
            {"title": "Research to wireframes", "weeks": 5, "skills": ["User interviews", "Information architecture", "Wireframing"], "milestone": "Wireframes validated with 5 users"},
            {"title": "Visual & prototyping", "weeks": 5, "skills": ["Figma", "Prototyping", "Accessibility"], "milestone": "Clickable high-fidelity prototype"},
            {"title": "Product thinking", "weeks": 4, "skills": ["Metrics & analytics", "Project Management", "Working with engineers"], "milestone": "Define success metrics for your design"},
            {"title": "Portfolio & job prep", "weeks": 3, "skills": ["Case-study writing", "Communication"], "milestone": "Portfolio with 3 end-to-end case studies"},
        ],
        "projects": [
            "End-to-end redesign of a local business's booking flow",
            "Accessible mobile app for a campus service",
            "Feature concept with research, prototype and success metrics",
        ],
        "interview": [
            "Walk me through your design process on a recent project.",
            "How do you balance user needs with business goals?",
            "How do you measure whether a design succeeded?",
            "Tell me about a time you had to cut scope.",
            "Design an app for students to find study partners.",
        ],
    },
]

ROLES_BY_NAME = {r["name"]: r for r in ROLES}


def roles_for_career(career):
    return [r for r in ROLES if r["career"] == career]
