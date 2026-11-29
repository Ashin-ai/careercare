"""
PDF career report
------------------
build_report(...) returns the bytes of a downloadable PDF for the student's
chosen career: their profile, top matches, why the chosen career fits, the
phased roadmap with timeline bars, skills to learn, weekly plan, project ideas
and interview questions.

Uses fpdf2 with its built-in Helvetica font, which only covers Latin-1, so all
text goes through _t() to swap symbols like "–", "✔" and "₹" for safe versions.
"""

from datetime import date

from fpdf import FPDF
from fpdf.enums import XPos, YPos

import career_knowledge as ck
import resources

GREEN = (47, 122, 85)
GREEN_DARK = (31, 77, 58)
GREEN_LIGHT = (228, 239, 231)
CREAM = (251, 247, 238)
CREAM_2 = (244, 237, 220)
INK = (30, 43, 38)
INK_2 = (85, 99, 92)

_REPLACE = {
    "–": "-", "—": "-", "‑": "-", "·": "-", "•": "-", "…": "...", "’": "'", "‘": "'", "“": '"', "”": '"',
    "✔": "[x]", "✓": "[x]", "○": "[ ]", "→": "->", "≈": "~", "★": "*", "₹": "Rs.", "×": "x",
}


def _t(text):
    text = str(text)
    for a, b in _REPLACE.items():
        text = text.replace(a, b)
    return text.encode("latin-1", errors="replace").decode("latin-1")


class _Report(FPDF):
    def header(self):
        self.set_fill_color(*GREEN_DARK)
        self.rect(0, 0, self.w, 16, style="F")
        self.set_xy(12, 4)
        self.set_font("Helvetica", "B", 12)
        self.set_text_color(255, 255, 255)
        self.cell(0, 8, "CareerCare  |  Personal career report", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_y(22)

    def footer(self):
        self.set_y(-12)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(*INK_2)
        self.cell(0, 6, _t(f"Generated {date.today():%d %b %Y}  -  page {self.page_no()}/{{nb}}  -  "
                           "AI suggestions: please discuss with a counselor"), align="C")

    # ---- helpers ----
    def h1(self, text):
        self.set_font("Helvetica", "B", 18)
        self.set_text_color(*GREEN_DARK)
        self.multi_cell(0, 9, _t(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def h2(self, text):
        if self.get_y() > self.h - 40:
            self.add_page()
        self.ln(3)
        self.set_font("Helvetica", "B", 13)
        self.set_text_color(*GREEN_DARK)
        self.cell(0, 8, _t(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*GREEN)
        self.set_line_width(0.5)
        self.line(self.l_margin, self.get_y(), self.l_margin + 30, self.get_y())
        self.ln(2.5)

    def para(self, text, size=10, color=INK, style=""):
        self.set_font("Helvetica", style, size)
        self.set_text_color(*color)
        self.multi_cell(0, 5.2, _t(text), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def bullets(self, items, numbered=False):
        self.set_font("Helvetica", "", 10)
        self.set_text_color(*INK)
        for i, item in enumerate(items, 1):
            mark = f"{i}." if numbered else "-"
            self.set_x(self.l_margin)
            self.cell(6, 5.2, mark)
            self.multi_cell(0, 5.2, _t(item), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    def kv_row(self, pairs):
        """A row of small label/value boxes."""
        n = len(pairs)
        gap = 3
        w = (self.w - self.l_margin - self.r_margin - gap * (n - 1)) / n
        y = self.get_y()
        for i, (label, value) in enumerate(pairs):
            x = self.l_margin + i * (w + gap)
            self.set_fill_color(*CREAM_2)
            self.rect(x, y, w, 16, style="F")
            self.set_xy(x + 3, y + 2)
            self.set_font("Helvetica", "", 7.5)
            self.set_text_color(*INK_2)
            self.cell(w - 6, 4, _t(label.upper()))
            self.set_xy(x + 3, y + 7)
            self.set_font("Helvetica", "B", 11)
            self.set_text_color(*GREEN_DARK)
            self.cell(w - 6, 6, _t(value))
        self.set_y(y + 19)


def build_report(profile, results, chosen_role, planned, roadmap, reasons=None, student_name=None):
    """
    profile      the profile dict from the form
    results      ranked role scores from recommender.score_roles()
    chosen_role  name of the role the student picked
    planned      phases from recommender.plan_timeline() for that role
    roadmap      roadmap dict (skill_gaps, weekly_plan, project_ideas, interview_questions)
    reasons      optional list of "why this fits" strings
    Returns PDF bytes.
    """
    info = ck.ROLES_BY_NAME.get(chosen_role, {})
    chosen = next((r for r in results if r["role"] == chosen_role), None)
    total_weeks = planned[-1]["end"] if planned else 0
    target = ck.TIMELINES.get(profile.get("timeline"), 0)

    pdf = _Report(format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(14, 22, 14)
    pdf.add_page()

    # ---- title ----
    pdf.para(f"Prepared for {student_name}" if student_name else "Your chosen career", 10, INK_2)
    pdf.h1(chosen_role)
    pdf.para(f"{info.get('career', '')}  -  {info.get('summary', '')}", 10.5, INK_2)
    pdf.ln(3)
    pdf.kv_row([
        ("Match score", f"{chosen['score']:.0%}" if chosen else "-"),
        ("Estimated time", f"{total_weeks:g} weeks"),
        ("Your target", f"{target} weeks" if target else "-"),
        ("Study pace", f"{profile.get('hours_per_week', '-')} h/week"),
    ])

    if reasons:
        pdf.h2("Why this career fits you")
        pdf.bullets(reasons)

    # ---- profile ----
    pdf.h2("Your profile")
    rows = [
        ("Education", f"{profile.get('education', '-')}, {profile.get('field', '-')}"),
        ("Experience", profile.get("experience", "-")),
        ("Skills", ", ".join(profile.get("skills", [])) or "-"),
        ("Interests", ", ".join(ck.INTERESTS.get(i, i) for i in profile.get("interests", [])) or "-"),
        ("Subjects", ", ".join(profile.get("chosen_subjects", profile.get("subjects", []))) or "-"),
        ("Priorities", ", ".join(profile.get("priorities", [])) or "-"),
    ]
    if profile.get("goal"):
        rows.append(("Goal", profile["goal"]))
    for label, value in rows:
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.set_text_color(*INK_2)
        pdf.cell(28, 5.2, _t(label))
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*INK)
        pdf.multi_cell(0, 5.2, _t(value), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ---- top matches with bars ----
    pdf.h2("Your top career matches")
    bar_x, bar_w = pdf.l_margin + 72, 90
    for r in results[:5]:
        y = pdf.get_y()
        is_chosen = r["role"] == chosen_role
        pdf.set_font("Helvetica", "B" if is_chosen else "", 9.5)
        pdf.set_text_color(*(GREEN_DARK if is_chosen else INK))
        pdf.cell(72, 6, _t(("> " if is_chosen else "") + r["role"]))
        pdf.set_fill_color(*CREAM_2)
        pdf.rect(bar_x, y + 1.3, bar_w, 3.6, style="F")
        pdf.set_fill_color(*(GREEN if is_chosen else (156, 197, 169)))
        pdf.rect(bar_x, y + 1.3, bar_w * max(0.0, min(1.0, r["score"])), 3.6, style="F")
        pdf.set_xy(bar_x + bar_w + 3, y)
        pdf.set_font("Helvetica", "B", 9.5)
        pdf.cell(0, 6, f"{r['score']:.0%}", new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # ---- roadmap ----
    pdf.h2("Your roadmap, phase by phase")
    if target and total_weeks > target:
        pdf.para(f"At {profile.get('hours_per_week')} h/week this plan takes about {total_weeks:g} weeks, "
                 f"longer than your {profile.get('timeline')} target. More weekly hours will shorten it.", 9.5, (154, 100, 18))
    scale = (pdf.w - pdf.l_margin - pdf.r_margin - 60) / max(total_weeks, target or 0, 1)
    for ph in planned:
        if pdf.get_y() > pdf.h - 55:
            pdf.add_page()
        y = pdf.get_y()
        pdf.set_fill_color(*GREEN_LIGHT)
        pdf.rect(pdf.l_margin, y, pdf.w - pdf.l_margin - pdf.r_margin, 7, style="F")
        pdf.set_xy(pdf.l_margin + 2, y + 0.5)
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_text_color(*GREEN_DARK)
        pdf.cell(0, 6, _t(f"Phase {ph['index']}: {ph['title']}   (weeks {ph['start'] + 1:g}-{ph['end']:g}, "
                          f"{ph['weeks']:g} wk)"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # mini timeline bar
        by = pdf.get_y() + 1
        pdf.set_fill_color(*CREAM_2)
        pdf.rect(pdf.l_margin + 60, by, scale * max(total_weeks, target or 0), 2.4, style="F")
        pdf.set_fill_color(*GREEN)
        pdf.rect(pdf.l_margin + 60 + scale * ph["start"], by, max(1.0, scale * ph["weeks"]), 2.4, style="F")
        pdf.set_xy(pdf.l_margin, by - 1.3)
        pdf.set_font("Helvetica", "", 8)
        pdf.set_text_color(*INK_2)
        pdf.cell(58, 5, "Timeline", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        for s in ph["skills"]:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.set_text_color(*(INK_2 if s["have"] else INK))
            pdf.set_x(pdf.l_margin + 3)
            pdf.cell(0, 5, _t(("[x] " if s["have"] else "[ ] ") + s["name"] + ("  (you have this)" if s["have"] else "")),
                     new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if ph.get("milestone"):
            pdf.set_font("Helvetica", "I", 9.5)
            pdf.set_text_color(*GREEN_DARK)
            pdf.set_x(pdf.l_margin + 3)
            pdf.multi_cell(0, 5, _t("Milestone: " + ph["milestone"]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(2)

    study = [ph for ph in resources.for_planned(planned) if ph["skills"]]
    if study:
        pdf.h2("Study materials")
        pdf.para("Hand-picked courses, books, official docs and practice sites for each skill you still need. "
                 "Click a title to open it.", 9, INK_2)
        for ph in study:
            if pdf.get_y() > pdf.h - 40:
                pdf.add_page()
            pdf.ln(1)
            pdf.set_font("Helvetica", "B", 10)
            pdf.set_text_color(*GREEN_DARK)
            pdf.cell(0, 6, _t(f"Phase {ph['index']}: {ph['title']}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            for s in ph["skills"]:
                pdf.set_font("Helvetica", "B", 9.5)
                pdf.set_text_color(*INK)
                pdf.set_x(pdf.l_margin + 3)
                pdf.cell(0, 5, _t(s["name"]), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
                for r in s["resources"]:
                    pdf.set_x(pdf.l_margin + 6)
                    pdf.set_font("Helvetica", "", 9)
                    pdf.set_text_color(*INK_2)
                    pdf.write(4.8, _t(f"{resources.KIND_LABEL[r['kind']]}{'' if r['free'] else ', paid'}: "))
                    pdf.set_font("Helvetica", "U", 9)
                    pdf.set_text_color(*GREEN)
                    pdf.write(4.8, _t(r["title"]), link=r["url"])
                    pdf.ln(5)
            pdf.ln(1)

    if roadmap.get("skill_gaps"):
        pdf.h2("Top skills to learn next")
        pdf.para(", ".join(roadmap["skill_gaps"]))
    if roadmap.get("weekly_plan"):
        pdf.h2("This week's plan")
        pdf.bullets(roadmap["weekly_plan"])
    if roadmap.get("project_ideas"):
        pdf.h2("Project ideas")
        pdf.bullets(roadmap["project_ideas"])
    if roadmap.get("interview_questions"):
        pdf.h2("Interview questions to practise")
        pdf.bullets(roadmap["interview_questions"], numbered=True)

    pdf.ln(4)
    pdf.para("How this was made: a Random Forest model trained on a career dataset predicts your career area from "
             "your skills, and that prediction is blended with how well your interests, subjects, work style and "
             "priorities fit each role. Use it as guidance alongside advice from a counselor.", 8.5, INK_2)
    return bytes(pdf.output())
