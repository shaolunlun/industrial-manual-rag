import streamlit as st
from api_client import ApiError, check, procedures

AGENT = "find"  # selectbox value: let the agent find the procedure
LABEL = {
    "skipped": ("Skipped", ":material/remove_circle:", "red"),
    "merged": ("Merged", ":material/call_merge:", "orange"),
    "reordered": ("Out of order", ":material/swap_vert:", "violet"),
}

st.caption(
    "Write what the technician did, one action per line, in the order they did it. The checker "
    "compares it with the documented procedure. Extra actions are fine; a documented step that "
    "is missing, done together with another, or done at the wrong time is flagged."
)

try:
    library = {p["id"]: p for p in procedures()}
except ApiError as error:
    st.error(str(error), title="Can't load the procedures")
    st.stop()

with st.form("check_form", border=False):
    text = st.text_area(
        "What the technician did, one action per line", key="actions", height=180,
        placeholder="Told the operators the press was going down\nSwitched the press off\n"
        "Put my lock and tag on the disconnect\nPressed start: nothing moved",
    )  # fmt: skip
    choice = st.selectbox(
        "Documented procedure", [AGENT, *library], key="procedure",
        format_func=lambda i: "Let the checker find it" if i == AGENT else library[i]["title"],
        help="Finding the procedure is the checker's least reliable step. If it picks the wrong "
        "one, choose it here and check again.",
    )  # fmt: skip
    submitted = st.form_submit_button("Check", type="primary", icon=":material/fact_check:")

if submitted:
    actions = [line.strip() for line in text.splitlines() if line.strip()]
    if not actions:
        st.warning("Write at least one action.")
    else:
        with st.spinner("Comparing with the documented procedure...", show_time=True):
            try:
                st.session_state.check_result = check(
                    actions, "", None if choice == AGENT else choice
                )
                st.session_state.check_actions = actions
                st.session_state.check_error = None
            except ApiError as error:
                st.session_state.check_result, st.session_state.check_error = None, str(error)

if error := st.session_state.get("check_error"):
    st.error(error, title="Check failed")

if result := st.session_state.get("check_result"):
    actions = st.session_state.check_actions
    p = result["procedure"]
    if p is None:
        st.warning(f"{result['message']} Choose the procedure above if it is one of them.",
                   title="No matching procedure")  # fmt: skip
    else:
        how = "you chose" if result["chosen_by"] == "user" else "found by the checker"
        st.markdown(f"**Compared with:** {p['title']} ({p['doc_id']}, PDF p. "
                    f"{', '.join(map(str, p['pages']))}; {how})")  # fmt: skip
        if result["chosen_by"] == "agent":
            st.caption("Not the right procedure? Choose it above and check again.")

        if not result["deviations"]:
            st.success("Every documented step was done, separately and in order.",
                       title="No deviations found")  # fmt: skip
        for d in result["deviations"]:
            name, icon, color = LABEL.get(d["type"], (d["type"], None, "gray"))
            with st.container(border=True):
                st.badge(name, icon=icon, color=color)
                st.markdown(f"{d['explanation']} (PDF p. {', '.join(map(str, d['pages']))})")

        steps = library[p["id"]]["steps"]
        done_in = {s["n"]: [i + 1 for i, a in enumerate(result["alignment"]) if s["n"] in a]
                   for s in steps}  # fmt: skip
        with st.expander("Step by step"):
            st.dataframe(
                [{"step": s["n"], "documented": s["text"],
                  "done in action": ", ".join(map(str, done_in[s["n"]])) or "not done"}
                 for s in steps],
                hide_index=True,
                alt="Each documented step and which of the technician's actions did it",
            )  # fmt: skip
            st.dataframe(
                [{"action": i, "what the technician did": a,
                  "documented steps": ", ".join(map(str, result["alignment"][i - 1])) or "extra"}
                 for i, a in enumerate(actions, 1)],
                hide_index=True,
                alt="Each action of the technician and which documented steps it performs",
            )  # fmt: skip
    st.caption(f"{result['model']} · {result['llm_calls']} LLM calls · {result['seconds']:.1f} s")
