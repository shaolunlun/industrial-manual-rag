import streamlit as st
from api_client import ApiError, ask

REFUSALS = {
    "low_score": "Nothing in the manuals is close enough to this question, so the model wasn't "
    "asked.",
    "not_in_sources": "The model read the closest passages and found that they don't contain "
    "the answer.",
    "uncited": "The model answered without citing a source, so the answer was withheld.",
}

st.caption(
    "Answers come only from OSHA safety booklets and the CLICK PLC and GS20 drive manuals. "
    "Each claim cites the page it came from; open a source to check it."
)

with st.form("ask_form", border=False):
    question = st.text_area(
        "Question", key="question", height=90, max_chars=1000,
        placeholder="For example: What must be done before removing a lockout device to test a "
        "machine?",
    )  # fmt: skip
    submitted = st.form_submit_button("Ask", type="primary", icon=":material/search:")

if submitted:
    if len(question.strip()) < 3:
        st.warning("Write a question first.")
    else:
        with st.spinner("Searching the manuals and writing an answer...", show_time=True):
            try:
                st.session_state.ask_result = ask(question.strip())
                st.session_state.ask_error = None
            except ApiError as error:
                st.session_state.ask_result, st.session_state.ask_error = None, str(error)

if error := st.session_state.get("ask_error"):
    st.error(error, title="No answer")

if result := st.session_state.get("ask_result"):
    if result["refused"]:
        st.warning(REFUSALS.get(result["refusal_reason"], ""), title=result["answer"],
                   icon=":material/help:")  # fmt: skip
    else:
        with st.container(border=True):
            st.markdown(result["answer"])

        st.subheader("Sources")
        for c in result["citations"]:
            printed = (
                f"p. {c['label']} (PDF p. {c['page']})" if c["label"] else f"PDF p. {c['page']}"
            )
            with st.expander(f"[{c['number']}] {c['title']}, {printed}"):
                st.markdown(c["text"])

    st.caption(f"{result['model']} · search {result['retrieval_seconds']:.2f} s · "
               f"LLM {result['llm_seconds']:.1f} s")  # fmt: skip
    with st.expander("What the search found"):
        st.dataframe(
            [{"chunk": r["chunk_id"], "document": r["doc_id"],
              "PDF pages": ", ".join(map(str, r["pages"])), "score": r["score"]}
             for r in result["retrieved"]],
            hide_index=True,
            alt="The five passages the search retrieved for this question, best match first, "
            "with their cosine similarity",
        )  # fmt: skip
