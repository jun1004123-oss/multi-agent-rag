from streamlit.testing.v1 import AppTest

from rag import config


def test_streamlit_chat_in_mock_mode():
    page = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=30).run()
    assert not page.exception and "MOCK" in page.warning[0].value
    page.chat_input[0].set_value("BM25가 뭐야?").run()
    assert not page.exception
    assert any("실행 경로" in c.value for c in page.caption)
    page.chat_input[0].set_value("단점은?").run()
    assert not page.exception and len(page.chat_message) == 4
