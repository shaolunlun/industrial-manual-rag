"""Demo UI on top of the API.

uv run streamlit run app/streamlit_app.py        (the API must be running: see api/main.py)
"""

import streamlit as st
from api_client import ApiError, health

st.set_page_config(page_title="Industrial manual assistant", page_icon=":material/menu_book:")

page = st.navigation(
    [
        st.Page(
            "app_pages/ask.py", title="Ask the manuals", icon=":material/menu_book:",
            help="Ask a question about the safety booklets and equipment manuals. Every answer "
            "cites document and page, or says it doesn't know.",
        ),
        st.Page(
            "app_pages/check.py", title="Check a procedure", icon=":material/checklist:",
            help="Describe what a technician did, step by step, and see which documented steps "
            "were skipped, merged or done out of order.",
        ),
    ],
    position="top",
)  # fmt: skip

st.title(page.title, icon=page.icon)
try:
    h = health()
    if h["llm_reachable"]:
        st.caption(f"Model: {h['llm_model']} (local) · {h['chunks']} chunks · "
                   f"{h['procedures']} documented procedures")  # fmt: skip
    else:
        st.error(f"The API is up, but it can't reach the language model ({h['llm_model']}). "
                 "Start Ollama, then reload.", title="Language model not reachable")  # fmt: skip
except ApiError as error:
    st.error(str(error), title="API not reachable")

page.run()
