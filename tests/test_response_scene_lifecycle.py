from pathlib import Path


INDEX_PATH = (
    Path(__file__).resolve().parent.parent
    / "static"
    / "index.html"
)


def read_index():
    return INDEX_PATH.read_text(
        encoding="utf-8",
    )


def test_scene_is_detached_from_scrolling_conversation():
    text = read_index()

    assert (
        'responseScene=document.querySelector(".space-scene")'
        in text
    )
    assert (
        "responseTerminal.insertBefore("
        "responseScene,conversation"
        in text
    )


def test_scene_has_explicit_restart_lifecycle():
    text = read_index()

    assert "function activateResponseScene()" in text
    assert (
        'responseTerminal.classList.remove("space-active")'
        in text
    )
    assert "void responseTerminal.offsetWidth" in text
    assert (
        'responseTerminal.classList.add("space-active")'
        in text
    )


def test_submit_uses_scene_activation_function():
    text = read_index()

    assert (
        "if(!message||question.disabled)return;"
        "activateResponseScene();"
        in text
    )


def test_scene_is_positioned_against_terminal_not_scroller():
    text = read_index()

    assert (
        ".terminal-window{position:relative;"
        in text
    )


def test_conversation_remains_above_persistent_scene():
    text = read_index()

    compact = "".join(text.split())

    assert (
        ".terminal-bar,#conversation{"
        "position:relative;z-index:10"
        in compact
    )
