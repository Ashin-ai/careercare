import pandas as pd
import streamlit as st

import auth
import core
import db
import theme
import trainer

theme.hero("Admin", "Manage who can use the app and keep the model improving with real feedback.", pill="Admin")
me = auth.current_user()

users_tab, model_tab = st.tabs([":material/group: Users", ":material/model_training: Model & feedback"])

# =================================================================
# Users
# =================================================================
with users_tab:
    users = db.list_users()
    counts = {r: sum(u["role"] == r for u in users) for r in db.ROLES}
    theme.cards([("Students", str(counts["student"]), "self sign-up"),
                 ("Counselors", str(counts["counselor"]), "review recommendations"),
                 ("Admins", str(counts["admin"]), "manage users & model")], highlight_first=False)

    st.dataframe(pd.DataFrame(users)[["id", "name", "email", "role", "created"]], hide_index=True, width="stretch",
                 column_config={"id": "ID", "name": "Name", "email": "Email", "role": "Role", "created": "Joined"})

    left, right = st.columns(2, gap="large")
    with left:
        with st.form("change_role"):
            st.markdown("**Change someone's role**")
            uid = st.selectbox("User", [u["id"] for u in users],
                               format_func=lambda i: next(f"{u['name']} ({u['email']}) · {u['role']}"
                                                          for u in users if u["id"] == i))
            new_role = st.segmented_control("New role", db.ROLES, default="counselor", required=True)
            if st.form_submit_button("Update role", icon=":material/manage_accounts:"):
                try:
                    db.set_user_role(uid, new_role)
                    if uid == me["id"]:
                        me["role"] = new_role
                    st.toast("Role updated", icon=":material/check:")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
    with right:
        with st.form("create_user", clear_on_submit=True):
            st.markdown("**Create a counselor or admin account**")
            name = st.text_input("Name")
            email = st.text_input("Email")
            password = st.text_input("Temporary password (8+ characters)", type="password")
            role = st.segmented_control("Role", ["counselor", "admin"], default="counselor", required=True)
            if st.form_submit_button("Create account", icon=":material/person_add:"):
                try:
                    db.create_user(email, name, password, role=role)
                    st.toast(f"Created {role} account for {name}", icon=":material/check:")
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        st.caption("Share the temporary password privately. Students create their own accounts on the sign-in page.")

    # ---- delete an account ----
    st.markdown("#### :material/person_remove: Delete an account")
    deletable = [u for u in users if u["id"] != me["id"]]
    if not deletable:
        st.caption("There are no other accounts. You can't delete your own account.")
    else:
        role_filter = st.segmented_control("Show", ["All", "student", "counselor", "admin"], default="All",
                                           required=True, key="delete_filter",
                                           format_func=lambda r: r if r == "All" else r.title() + "s")
        shown = [u for u in deletable if role_filter == "All" or u["role"] == role_filter]
        if not shown:
            st.caption(f"No {role_filter} accounts to delete.")
        else:
            target_id = st.selectbox(
                "Account", [u["id"] for u in shown], key="delete_target",
                format_func=lambda i: next(f"{u['name']} ({u['email']}) · {u['role']}" for u in shown if u["id"] == i))

            @st.dialog("Delete account")
            def confirm_delete(user):
                activity = db.user_activity(user["id"])
                st.markdown(f"Delete **{user['name']}** ({user['email']}, {user['role']})? This can't be undone.")
                st.markdown(f"- Their **{activity['roadmaps']} saved roadmap(s)** and progress will be deleted.\n"
                            f"- Their **{activity['recommendations']} recommendation(s)** are kept anonymised for "
                            "statistics and model training, unless you tick the box below.")
                wipe = st.checkbox("Also delete their recommendations and feedback completely")
                c1, c2 = st.columns(2)
                if c1.button("Delete", type="primary", icon=":material/delete_forever:", width="stretch"):
                    try:
                        db.delete_user(user["id"], delete_history=wipe)
                        st.session_state.deleted_msg = f"Deleted {user['name']}'s account."
                        st.rerun()
                    except ValueError as e:
                        st.error(str(e))
                if c2.button("Cancel", width="stretch"):
                    st.rerun()

            if st.button("Delete this account…", icon=":material/delete:", key="delete_open"):
                confirm_delete(next(u for u in shown if u["id"] == target_id))
        st.caption("You can't delete your own account or the last admin. Counselors' past reviews keep their "
                   "name for the audit trail.")
    msg = st.session_state.pop("deleted_msg", None)
    if msg:
        st.toast(msg, icon=":material/delete:")

# =================================================================
# Model & feedback
# =================================================================
with model_tab:
    stats = db.get_submission_stats()
    examples = db.training_examples()
    n_override = sum(e["source"] == "override" for e in examples)
    n_liked = len(examples) - n_override
    theme.cards([
        ("New training examples", str(len(examples)), f"{n_override} counselor corrections · {n_liked} thumbs up"),
        ("Student feedback", f"{stats['thumbs_up']} 👍 · {stats['thumbs_down']} 👎",
         f"{stats['needs_review']} waiting for a counselor"),
        ("Recommendations made", str(stats["total_submissions"]), "all time"),
    ])

    st.markdown("#### How the feedback loop works")
    st.markdown(
        "1. Students rate their chosen career with 👍 or 👎.\n"
        "2. 👎 goes to the counselor review queue; counselors save the correct career area.\n"
        "3. Corrections and 👍 ratings become extra training rows (skills → career).\n"
        "4. Retraining adds them to the training data and tests on the **same held-out test set** as before. "
        "The new model is only used if it's at least as accurate; the old one is backed up."
    )

    if examples:
        with st.expander(f"See the {len(examples)} new training examples"):
            st.dataframe(pd.DataFrame(examples), hide_index=True, width="stretch",
                         column_config={"submission_id": "Submission", "skills": "Skills",
                                        "career": "Label", "source": "Source"})

    if st.button("Retrain the model with feedback", type="primary", icon=":material/model_training:",
                 disabled=not examples, help=None if examples else "No new training examples yet"):
        with st.status("Retraining the Random Forest…", expanded=True) as status:
            st.write(f"Adding {len(examples)} examples to the training data and training 200 trees…")
            result = trainer.retrain(examples)
            st.write(f"Accuracy on the held-out test set: {result['before']:.1%} before → "
                     f"{result['after']:.1%} after")
            if result["better"]:
                backup = trainer.activate(result)
                core.reload_models()
                try:
                    import evaluation
                    evaluation.clear_cache()
                except (ImportError, AttributeError):
                    pass
                st.write(f"New model activated. Previous model backed up to `{backup}`.")
                status.update(label="Model retrained and activated", state="complete")
            else:
                st.write("The new model was less accurate, so the current model was kept.")
                status.update(label="Retrained, but kept the current model", state="error")
        db.log_model_version(result["before"], result["after"], result["extra_rows"], result["better"], me["name"],
                             "" if result["better"] else "not activated: lower accuracy")

    versions = db.list_model_versions()
    if versions:
        st.markdown("#### Retraining history")
        st.dataframe(pd.DataFrame(versions), hide_index=True, width="stretch",
                     column_config={
                         "id": None, "created": "When", "run_by": "By", "extra_rows": "Extra rows",
                         "accuracy_before": st.column_config.NumberColumn("Accuracy before", format="percent"),
                         "accuracy_after": st.column_config.NumberColumn("Accuracy after", format="percent"),
                         "activated": st.column_config.CheckboxColumn("Activated"), "note": "Note",
                     })
