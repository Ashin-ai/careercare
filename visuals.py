"""
Visualisations for the Career Recommendation app.

* *_dot()   functions return Graphviz DOT strings for st.graphviz_chart
            (rendered in the browser - no graphviz install needed)
* chart_*() functions return Altair charts for st.altair_chart

Colours: career classes use a fixed, colour-blind-validated categorical order
(career_knowledge.CLASS_COLORS) so a career keeps its colour on every chart.
"""

import html

import altair as alt
import numpy as np
import pandas as pd

import career_knowledge as ck

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
LINE = "#c3c2b7"
GOOD = "#006300"
SERIES_1 = "#2a78d6"
SERIES_2 = "#eb6834"
GREEN = "#2F7A55"   # theme primary
AMBER = "#D9A93E"
CREAM = "#FBF7EE"   # page background (stacked-bar spacers)
CARD = "#FFFDF8"    # diagram background
NEUTRAL = "#d9d8d2"
FONT = "Helvetica,Arial,sans-serif"


def tint(hex_color, amount=0.78):
    """Mix a colour with white (amount = share of white)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    mix = lambda c: int(c + (255 - c) * amount)
    return f"#{mix(r):02x}{mix(g):02x}{mix(b):02x}"


def _q(text):
    """Escape for a quoted DOT string."""
    return str(text).replace("\\", "\\\\").replace('"', '\\"')


def _h(text):
    """Escape for a DOT HTML-like label."""
    return html.escape(str(text), quote=True)


def _wrap(text, width=26):
    words, lines, cur = str(text).split(), [], ""
    for w in words:
        if cur and len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def _header(rankdir="TB"):
    return (
        f'digraph G {{\n  rankdir={rankdir}; bgcolor="{CARD}"; pad=0.3; nodesep=0.35; ranksep=0.45;\n'
        f'  node [fontname="{FONT}", fontsize=11, fontcolor="{INK}", color="{LINE}", style="rounded,filled", fillcolor="white", shape=box];\n'
        f'  edge [fontname="{FONT}", fontsize=10, fontcolor="{INK_2}", color="{MUTED}", arrowsize=0.7];\n'
    )


# =================================================================
# ALGORITHM DIAGRAMS
# =================================================================
def pipeline_dot(stats):
    """End-to-end flow of how the recommendation was produced, with real numbers."""
    top_color = ck.CLASS_COLORS.get(stats["top_career"], SERIES_1)
    ml_label = (f"Random Forest\\n200 decision trees vote\\n{stats['top_votes']} trees → {_q(stats['top_career_short'])}"
                if stats["ml_used"] else "Random Forest\\n(skipped: no known skills)")
    return _header("LR") + f"""
  subgraph cluster_in {{ label="Your profile"; fontname="{FONT}"; fontsize=11; fontcolor="{INK_2}"; style="rounded,dashed"; color="{LINE}";
    skills [label="Skills\\n{stats['n_skills']} entered"];
    profile [label="Interests · subjects\\nwork style · priorities"];
  }}
  match [label="Clean & match\\n{stats['n_recognised']} skills recognised\\n{stats['n_fuzzy']} typo-corrected"];
  tfidf [label="TF-IDF vector\\n{stats['n_nonzero']} of {stats['n_features']}\\nfeatures active"];
  rf [label="{ml_label}", fillcolor="{tint(top_color)}", color="{top_color}"];
  fit [label="Profile-fit scoring\\n{stats['n_roles']} specific roles"];
  blend [label="Blend\\n{stats['ml_pct']}% ML + {100 - stats['ml_pct']}% profile fit", shape=diamond, style="filled", fillcolor="white"];
  role [label="Top role\\n{_q(stats['top_role'])}", fillcolor="{tint(top_color, 0.6)}", color="{top_color}", penwidth=2];
  roadmap [label="Personalised\\nroadmap", shape=note, style="filled"];
  skills -> match -> tfidf -> rf -> blend;
  profile -> fit -> blend;
  skills -> fit [style=dashed, label="skill overlap"];
  blend -> role -> roadmap;
}}
"""


def tree_path_dot(steps, tree_index, max_splits=22):
    """The chain of yes/no questions one tree asks for this student."""
    splits = [s for s in steps if "feature" in s]
    leaf = steps[-1]
    show = list(range(len(splits)))
    hidden = 0
    if len(splits) > max_splits:
        keep = max_splits // 2
        show = list(range(keep)) + list(range(len(splits) - keep, len(splits)))
        hidden = len(splits) - 2 * keep

    out = [_header("TB"), f'  label="Tree #{tree_index}: the questions it asked about your skills"; labelloc=t; fontname="{FONT}"; fontsize=12;\n']
    prev, prev_answer = None, None
    for pos, i in enumerate(show):
        s = splits[i]
        color = ck.CLASS_COLORS.get(s["class"], MUTED)
        nid = f"n{s['node']}"
        out.append(f'  {nid} [label="Has \\"{_q(s["feature"])}\\"?\\nleaning {_q(ck.CLASS_SHORT.get(s["class"], s["class"]))} ({s["purity"]:.0%})", '
                   f'fillcolor="{tint(color, 0.82)}", color="{color}"];\n')
        other = f"o{s['node']}"
        out.append(f'  {other} [label="{"no" if s["went_right"] else "yes"} → other branch", shape=plaintext, style="", fontcolor="{MUTED}", fontsize=9];\n')
        out.append(f'  {nid} -> {other} [style=dashed, color="{NEUTRAL}", arrowhead=none];\n')
        if prev:
            out.append(f'  {prev} -> {nid} [label=" {prev_answer}", penwidth=2, color="{INK_2}"];\n')
        if hidden and pos == len(show) // 2 - 1:
            out.append(f'  gap [label="… {hidden} more questions …", shape=plaintext, style="", fontcolor="{MUTED}"];\n')
            answer = "yes" if s["went_right"] else "no"
            out.append(f'  {nid} -> gap [label=" {answer}", penwidth=2, color="{INK_2}"];\n')
            prev, prev_answer = "gap", ""
        else:
            prev = nid
            prev_answer = f"yes (weight {s['value']:.2f})" if s["went_right"] else "no"
    color = ck.CLASS_COLORS.get(leaf["class"], MUTED)
    out.append(f'  leaf [label="Vote: {_q(leaf["class"])}\\n{leaf["purity"]:.0%} of {leaf["samples"]} training rows here", '
               f'shape=box, fillcolor="{tint(color, 0.55)}", color="{color}", penwidth=2.5, fontsize=12];\n')
    if prev:
        out.append(f'  {prev} -> leaf [label=" {prev_answer}", penwidth=2, color="{INK_2}"];\n')
    out.append("}\n")
    return "".join(out)


def surrogate_dot(surrogate_tree, feature_names, classes, path_nodes):
    """Whole shallow surrogate tree; the student's path is highlighted."""
    t = surrogate_tree.tree_
    tree_classes = surrogate_tree.classes_
    out = [_header("TB"), '  nodesep=0.2; ranksep=0.5;\n']
    for node in range(t.node_count):
        on_path = node in path_nodes
        dist = t.value[node][0]
        cls = classes[int(tree_classes[int(np.argmax(dist))])]
        color = ck.CLASS_COLORS.get(cls, MUTED)
        is_leaf = t.children_left[node] == t.children_right[node]
        pen = 3 if on_path else 1
        border = INK if on_path else color
        font = INK if on_path else INK_2
        if is_leaf:
            share = dist.max() / dist.sum() if dist.sum() else 0
            label = f"{ck.CLASS_SHORT.get(cls, cls)}\\n{t.n_node_samples[node]} rows · {share:.0%}"
            if on_path:
                label = "★ YOU ★\\n" + label
            out.append(f'  n{node} [label="{_q(label)}", fillcolor="{tint(color, 0.45 if on_path else 0.8)}", '
                       f'color="{border}", penwidth={pen}, fontcolor="{font}"];\n')
        else:
            feat = feature_names[t.feature[node]].strip()
            out.append(f'  n{node} [label="Has \\"{_q(feat)}\\"?", shape=box, fillcolor="{"white" if on_path else "#f4f4f1"}", '
                       f'color="{border}", penwidth={pen}, fontcolor="{font}"];\n')
            for child, answer in ((t.children_left[node], "no"), (t.children_right[node], "yes")):
                edge_on = on_path and child in path_nodes
                style = f'penwidth=2.5, color="{INK}", fontcolor="{INK}"' if edge_on else f'color="{NEUTRAL}"'
                out.append(f'  n{node} -> n{child} [label=" {answer}", {style}];\n')
    out.append("}\n")
    return "".join(out)


# =================================================================
# ROADMAP DIAGRAM
# =================================================================
def roadmap_dot(planned, role_name, career, known_skills, max_known=6, color=None):
    color = color or ck.CLASS_COLORS.get(career, SERIES_1)
    out = [_header("TB"), '  ranksep=0.35;\n']

    known = known_skills[:max_known]
    rows = "".join(f'<TR><TD ALIGN="LEFT"><FONT COLOR="{GOOD}">✔</FONT> {_h(s)}</TD></TR>' for s in known)
    if len(known_skills) > max_known:
        rows += f'<TR><TD ALIGN="LEFT"><FONT COLOR="{MUTED}">+{len(known_skills) - max_known} more</FONT></TD></TR>'
    if not rows:
        rows = f'<TR><TD ALIGN="LEFT"><FONT COLOR="{MUTED}">Starting from scratch</FONT></TD></TR>'
    out.append(f'  start [shape=plaintext, style="", label=<<TABLE BORDER="1" COLOR="{LINE}" CELLBORDER="0" CELLPADDING="4" BGCOLOR="white">'
               f'<TR><TD><B>You today</B></TD></TR>{rows}</TABLE>>];\n')

    prev = "start"
    for ph in planned:
        pid, mid = f"p{ph['index']}", f"m{ph['index']}"
        skill_rows = ""
        for s in ph["skills"]:
            if s["have"]:
                cell = f'<FONT COLOR="{GOOD}">✔</FONT> <FONT COLOR="{MUTED}">{_h(s["name"])} (have)</FONT>'
            elif s.get("learned"):
                cell = f'<FONT COLOR="{GOOD}">✔ {_h(s["name"])} (learned)</FONT>'
            else:
                cell = f"○ {_h(s['name'])}"
            skill_rows += f'<TR><TD ALIGN="LEFT">{cell}</TD></TR>'
        weeks = f"Weeks {ph['start'] + 1:g}–{ph['end']:g}" if ph["weeks"] > 1 else f"Week {ph['start'] + 1:g}"
        out.append(
            f'  {pid} [shape=plaintext, style="", label=<<TABLE BORDER="1" COLOR="{color}" CELLBORDER="0" CELLPADDING="4" BGCOLOR="white">'
            f'<TR><TD BGCOLOR="{tint(color, 0.7)}" ALIGN="LEFT"><B>Phase {ph["index"]} · {_h(ph["title"])}</B></TD></TR>'
            f'<TR><TD ALIGN="LEFT"><FONT COLOR="{INK_2}">{weeks} ({ph["weeks"]:g} wk)</FONT></TD></TR>'
            f'{skill_rows}</TABLE>>];\n'
        )
        milestone = "\\n".join(_q(line) for line in _wrap("Milestone: " + ph["milestone"], 30))
        out.append(f'  {mid} [label="{milestone}", shape=note, style="filled", fillcolor="#fff7e0", color="{LINE}", fontsize=10];\n')
        out.append(f'  {{ rank=same; {pid}; {mid}; }}\n')
        out.append(f'  {pid} -> {mid} [style=dashed, arrowhead=none, color="{LINE}"];\n')
        out.append(f'  {prev} -> {pid} [penwidth=2, color="{color}"];\n')
        prev = pid

    total = planned[-1]["end"] if planned else 0
    out.append(f'  goal [label="Job-ready: {_q(role_name)}\\n≈ {total:g} weeks", shape=box, style="rounded,filled,bold", '
               f'fillcolor="{tint(color, 0.45)}", color="{color}", penwidth=2.5, fontsize=13];\n')
    out.append(f'  {prev} -> goal [penwidth=2, color="{color}"];\n')
    out.append("}\n")
    return "".join(out)


# =================================================================
# ALTAIR CHARTS
# =================================================================
def _class_scale(classes):
    return alt.Scale(domain=list(classes), range=[ck.CLASS_COLORS.get(c, MUTED) for c in classes])


def chart_probabilities(classes, probs):
    df = pd.DataFrame({"Career": classes, "Probability": probs,
                       "Short": [ck.CLASS_SHORT.get(c, c) for c in classes]})
    base = alt.Chart(df).encode(
        y=alt.Y("Short:N", sort="-x", title=None),
        x=alt.X("Probability:Q", axis=alt.Axis(format="%"), title="Random Forest probability", scale=alt.Scale(domain=[0, 1])),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color("Career:N", scale=_class_scale(classes), legend=None),
        tooltip=[alt.Tooltip("Career:N"), alt.Tooltip("Probability:Q", format=".1%")],
    )
    labels = base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("Probability:Q", format=".0%"))
    return (bars + labels).properties(height=alt.Step(34))


def chart_forest_votes(classes, votes, cols=25):
    """Every one of the 200 trees as a square, coloured by the career it voted for."""
    df = pd.DataFrame({
        "Tree": [f"Tree #{i}" for i in range(len(votes))],
        "col": [i % cols for i in range(len(votes))],
        "row": [i // cols for i in range(len(votes))],
        "Career": [classes[v] for v in votes],
    })
    order = sorted(set(df["Career"]), key=lambda c: -list(df["Career"]).count(c))
    df["Career"] = pd.Categorical(df["Career"], categories=order, ordered=True)
    df = df.sort_values("Career").reset_index(drop=True)
    df["col"] = df.index % cols
    df["row"] = df.index // cols
    return alt.Chart(df).mark_square(size=150, opacity=1).encode(
        x=alt.X("col:O", axis=None),
        y=alt.Y("row:O", axis=None),
        color=alt.Color("Career:N", scale=_class_scale(classes), legend=alt.Legend(title="Tree voted for", orient="bottom", columns=2)),
        tooltip=["Tree", "Career"],
    ).properties(height=alt.Step(22))


def chart_tfidf(tfidf, top=15):
    df = pd.DataFrame(tfidf[:top])
    base = alt.Chart(df).encode(
        y=alt.Y("skill:N", sort="-x", title=None),
        x=alt.X("weight:Q", title="TF-IDF weight (rarer, more specific skills weigh more)"),
    )
    bars = base.mark_bar(cornerRadiusEnd=4, height=14, color=GREEN).encode(
        tooltip=[alt.Tooltip("skill:N", title="Skill token"), alt.Tooltip("weight:Q", format=".3f")]
    )
    labels = base.mark_text(align="left", dx=4, fontSize=10).encode(text=alt.Text("weight:Q", format=".2f"))
    return (bars + labels).properties(height=alt.Step(26))


def chart_influence(influence, career):
    short = ck.CLASS_SHORT.get(career, career)
    toward, away = f"Pushes toward {short}", "Pulls away"
    df = pd.DataFrame(influence)
    df["direction"] = np.where(df["impact"] >= 0, toward, away)
    base = alt.Chart(df).encode(
        y=alt.Y("skill:N", sort="-x", title=None),
        x=alt.X("impact:Q", axis=alt.Axis(format="+%"), title=f"Effect on {short} probability"),
    )
    bars = base.mark_bar(cornerRadius=3, height=14).encode(
        color=alt.Color("direction:N", scale=alt.Scale(domain=[toward, away], range=[GREEN, "#e34948"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        tooltip=[alt.Tooltip("skill:N", title="Skill"), alt.Tooltip("impact:Q", title="Influence", format="+.1%")],
    )
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=LINE).encode(x="x:Q")
    return (rule + bars).properties(height=alt.Step(26))


FIT_LABELS = {"ml": "ML prediction", "interests": "Interests", "work_style": "Work style",
              "subjects": "Subjects", "skills": "Skill overlap", "priorities": "Priorities"}
FIT_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#4a3aa7"]


def chart_role_breakdown(results, top=6):
    rows = []
    for rank, r in enumerate(results[:top]):
        parts = {"ml": r["ml_part"], **r["fit_parts"]}
        for order, (k, v) in enumerate(parts.items()):
            rows.append({"Role": r["role"], "rank": rank, "Component": FIT_LABELS[k], "order": order,
                         "Points": round(v * 100, 1), "Total": round(r["score"] * 100)})
    df = pd.DataFrame(rows)
    comps = list(FIT_LABELS.values())
    order = [r["role"] for r in results[:top]]  # best match first
    bars = alt.Chart(df).mark_bar(height=20, stroke=CREAM, strokeWidth=2).encode(
        y=alt.Y("Role:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
        x=alt.X("sum(Points):Q", title="Match score (out of 100)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Component:N", scale=alt.Scale(domain=comps, range=FIT_COLORS),
                        legend=alt.Legend(title=None, orient="bottom", columns=3)),
        order=alt.Order("order:Q"),
        tooltip=["Role", "Component", alt.Tooltip("Points:Q", title="Points"), alt.Tooltip("Total:Q", title="Total score")],
    )
    totals = alt.Chart(df.drop_duplicates("Role")).mark_text(align="left", dx=4, fontSize=11, fontWeight="bold").encode(
        y=alt.Y("Role:N", sort=order), x="Total:Q", text="Total:Q")
    return (bars + totals).properties(height=alt.Step(40))


def chart_traits(user_traits, role_traits, role_name):
    rows = []
    for key, (label, _, _) in ck.TRAITS.items():
        rows.append({"Trait": label, "Who": "You", "Level": user_traits[key]})
        rows.append({"Trait": label, "Who": role_name, "Level": role_traits[key]})
    df = pd.DataFrame(rows)
    who = ["You", role_name]
    y = alt.Y("Trait:N", title=None, sort=[t[0] for t in ck.TRAITS.values()],
              axis=alt.Axis(labelLimit=200, labelPadding=8, domain=False, ticks=False))
    x = alt.X("Level:Q", scale=alt.Scale(domain=[1, 5]), title="1 = low · 5 = high", axis=alt.Axis(tickCount=5))
    # dumbbell: a line joins your level and the role's level for each trait
    gap = alt.Chart(df).mark_line(color=LINE, strokeWidth=3).encode(y=y, x=x, detail="Trait:N")
    dots = alt.Chart(df).mark_circle(size=170, opacity=1, stroke=CREAM, strokeWidth=2).encode(
        y=y, x=x,
        color=alt.Color("Who:N", scale=alt.Scale(domain=who, range=[GREEN, AMBER]),
                        legend=alt.Legend(title=None, orient="bottom", labelLimit=260)),
        tooltip=["Trait", "Who", "Level"],
    )
    return (gap + dots).properties(height=alt.Step(38))


def chart_gantt(planned, target_weeks, color):
    df = pd.DataFrame([{
        "Phase": f"{p['index']}. {p['title']}", "index": p["index"], "start": p["start"], "end": p["end"],
        "Weeks": p["weeks"], "Covered": f"{p['coverage']:.0%}", "Milestone": p["milestone"],
    } for p in planned])
    total = df["end"].max()
    domain_max = max(total, target_weeks) * 1.08
    y = alt.Y("Phase:N", sort=alt.EncodingSortField("index"), title=None, axis=alt.Axis(labelLimit=240))
    bars = alt.Chart(df).mark_bar(cornerRadius=4, height=20, color=color).encode(
        y=y,
        x=alt.X("start:Q", title="Week", scale=alt.Scale(domain=[0, domain_max])),
        x2="end:Q",
        tooltip=["Phase", alt.Tooltip("Weeks:Q", title="Duration (weeks)"),
                 alt.Tooltip("Covered:N", title="Skills you already have"), "Milestone"],
    )
    text = alt.Chart(df).mark_text(align="left", dx=4, fontSize=10, color=INK_2).encode(
        y=y, x="end:Q", text=alt.Text("Weeks:Q", format=".1~f"))
    target = pd.DataFrame({"x": [target_weeks], "label": [f"Your target ({target_weeks} wk)"]})
    rule = alt.Chart(target).mark_rule(strokeDash=[5, 4], color="#e34948", strokeWidth=2).encode(x="x:Q")
    rule_label = alt.Chart(target).mark_text(align="right", dx=-4, dy=-6, color="#e34948", fontSize=11).encode(
        x="x:Q", y=alt.value(0), text="label:N")
    return (bars + text + rule + rule_label).properties(height=alt.Step(44))


def chart_phase_coverage(planned):
    rows = []
    for p in planned:
        have = sum(s["have"] for s in p["skills"])
        rows.append({"Phase": f"{p['index']}. {p['title']}", "index": p["index"], "Status": "Done", "Skills": have, "o": 0})
        rows.append({"Phase": f"{p['index']}. {p['title']}", "index": p["index"], "Status": "To learn", "Skills": len(p["skills"]) - have, "o": 1})
    df = pd.DataFrame(rows)
    return alt.Chart(df).mark_bar(height=16, stroke=CREAM, strokeWidth=2).encode(
        y=alt.Y("Phase:N", sort=alt.EncodingSortField("index"), title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X("sum(Skills):Q", title="Skills in phase", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Status:N", scale=alt.Scale(domain=["Done", "To learn"], range=[GREEN, "#E6DCC3"]),
                        legend=alt.Legend(title=None, orient="bottom")),
        order=alt.Order("o:Q"),
        tooltip=["Phase", "Status", "Skills"],
    ).properties(height=alt.Step(34))
