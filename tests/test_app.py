from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def text(at):
    return " ".join(m.value for m in at.markdown)


def test_every_view_and_delivery():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and "€37,200" in text(at)
    at.radio[0].set_value("PO-7802").run()
    assert not at.exception and "Nothing to claim" in text(at)
    at.radio[0].set_value("PO-7815").run()
    assert not at.exception and "No claim yet" in text(at)
    next(b for b in at.button if b.label == "It is damaged").click().run()
    assert not at.exception and "(you)" in text(at)
    for v in ("Try your own box", "How often is it right?", "How it works"):
        at.segmented_control[0].set_value(v).run()
        assert not at.exception, v
