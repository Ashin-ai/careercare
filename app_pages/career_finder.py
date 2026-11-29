import streamlit as st

import auth
import student_ui
import theme

user = auth.current_user()
first_name = user["name"].split()[0] if not user.get("guest") else "there"

theme.hero(
    f"Hi {first_name}, let's find the career that fits you",
    "Tell us about your skills, interests and how you like to work. You'll get your top career matches, "
    "choose the one you want, and get a roadmap, interview prep, a PDF report and an AI mentor for it.",
)

student_ui.resume_box()
submitted, profile = student_ui.profile_form()
if submitted:
    if not profile["skills"] and not profile["interests"]:
        st.warning("Please pick at least one skill or interest.")
    else:
        st.session_state.result = student_ui.run_recommendation(profile)

res = st.session_state.get("result")
if res:
    st.divider()
    student_ui.render_results(res)

st.divider()
st.markdown(
    '<div class="cc-footer">Model: Random Forest trained on Career_Dataset.xlsx, blended with a transparent '
    "profile-fit score · Roadmaps: GenAI (LLM) component with an offline fallback</div>",
    unsafe_allow_html=True,
)
