"""The Streamlit UI, run in-process by AppTest, with the API calls replaced by fakes."""

from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = "../app/streamlit_app.py"
HEALTH = {"status": "ok", "llm_model": "fake", "llm_reachable": True, "chunks": 1, "procedures": 1}
PROC = {"id": "fuse", "title": "Change a fuse", "doc_id": "d", "pages": [3], "ordered": True,
        "steps": [{"n": 1, "text": "Switch off", "page": 3},
                  {"n": 2, "text": "Replace the fuse", "page": 3}]}  # fmt: skip
ANSWER = {
    "answer": "Switch it off first [1].", "refused": False, "refusal_reason": "",
    "citations": [{"number": 1, "doc_id": "d", "title": "Fuse manual", "page": 3, "label": "3-1",
                   "text": "Always switch off before opening."}],
    "retrieved": [{"chunk_id": "d:256:0001", "doc_id": "d", "pages": [3], "score": 0.8}],
    "retrieval_seconds": 0.1, "llm_seconds": 2.0, "model": "fake",
}  # fmt: skip


def test_ask_shows_the_answer_and_its_source():
    with patch("api_client.health", return_value=HEALTH), \
         patch("api_client.ask", return_value=ANSWER) as ask:  # fmt: skip
        at = AppTest.from_file(APP, default_timeout=30).run()
        at.text_area(key="question").set_value("What first?")
        at.button[0].click().run()
    assert not at.exception
    ask.assert_called_once_with("What first?")
    assert "Switch it off first [1]." in [m.value for m in at.markdown]
    assert at.expander[0].label == "[1] Fuse manual, p. 3-1 (PDF p. 3)"


def test_ask_explains_a_refusal():
    refused = ANSWER | {"refused": True, "refusal_reason": "low_score", "citations": [],
                        "answer": "I don't know."}  # fmt: skip
    with patch("api_client.health", return_value=HEALTH), \
         patch("api_client.ask", return_value=refused):  # fmt: skip
        at = AppTest.from_file(APP, default_timeout=30).run()
        at.text_area(key="question").set_value("Sourdough?")
        at.button[0].click().run()
    assert not at.exception and "close enough" in at.warning[0].value


def test_api_down_is_shown_as_an_error():
    from api_client import ApiError

    with patch("api_client.health", side_effect=ApiError("Can't reach the API")):
        at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception and "Can't reach the API" in at.error[0].value


def test_check_shows_deviations_and_lets_the_user_pick_the_procedure():
    report = {"procedure": {k: PROC[k] for k in ("id", "title", "doc_id", "pages", "ordered")},
              "chosen_by": "user", "alignment": [[1]], "message": "", "llm_calls": 1,
              "seconds": 1.0, "model": "fake",
              "deviations": [{"type": "skipped", "steps": [2], "pages": [3],
                              "explanation": "No action performs step 2 (Replace the fuse)."}]}  # fmt: skip
    with patch("api_client.health", return_value=HEALTH), \
         patch("api_client.procedures", return_value=[PROC]), \
         patch("api_client.check", return_value=report) as check:  # fmt: skip
        at = AppTest.from_file(APP, default_timeout=30).run()
        at.switch_page("app_pages/check.py").run()
        at.text_area(key="actions").set_value("Turned it off\n\n")
        at.selectbox(key="procedure").select("fuse")
        at.button[0].click().run()
    assert not at.exception
    check.assert_called_once_with(["Turned it off"], "", "fuse")
    assert any("Skipped" in m.value for m in at.markdown)  # st.badge is markdown inside
    assert any("step 2" in m.value for m in at.markdown)
