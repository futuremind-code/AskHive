from pathlib import Path


INDEX = Path("static/index.html")


def index_text():
    return INDEX.read_text(
        encoding="utf-8",
    )


def test_assistant_has_markdown_renderer():
    text = index_text()

    assert "function renderAssistantMarkdown(" in text


def test_typing_still_uses_text_content():
    text = index_text()

    assert 'el.textContent+=text[i]' in text


def test_markdown_render_happens_after_typing():
    text = index_text()

    typing = text.index(
        'el.textContent+=text[i]'
    )

    rendered = text.index(
        "renderAssistantMarkdown(el,text)",
        typing,
    )

    assert rendered > typing


def test_renderer_does_not_assign_unsanitized_inner_html():
    text = index_text()

    assert "el.innerHTML=marked" not in text
    assert "output.innerHTML=marked" not in text
    assert "DOMParser" not in text


def test_markdown_styles_exist():
    text = index_text()

    required = (
        ".assistant-message h2",
        ".assistant-message h3",
        ".assistant-message p",
        ".assistant-message ul",
        ".assistant-message ol",
        ".assistant-message code",
        ".assistant-message pre",
        ".assistant-message blockquote",
        ".assistant-message a",
    )

    for selector in required:
        assert selector in text


def test_plain_text_fallback_remains():
    text = index_text()

    assert "appendTextWithInlineMarkdown" in text
    assert "document.createTextNode" in text
