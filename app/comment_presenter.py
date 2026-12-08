from datetime import datetime


DEFAULT_PRESENT_LIMIT = 5
MAX_EXCERPT_CHARS = 320


def _format_date(value):
    if not value:
        return "Unknown date"

    try:
        parsed = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )
        return parsed.strftime("%B %d, %Y")
    except (TypeError, ValueError):
        return str(value)


def _excerpt(value, limit=MAX_EXCERPT_CHARS):
    text = str(value or "").strip()

    if not text:
        return "(No comment text supplied.)"

    text = " ".join(text.split())

    if len(text) > limit:
        text = text[:limit].rstrip() + "..."

    return text


def _relationship_label(comment):
    relationship = comment.get("relationship")
    parent = comment.get("immediate_parent_author")

    if relationship == "direct_reply_to_root_content":
        if parent:
            return (
                f"Direct reply to root content "
                f"(immediate parent: @{parent})"
            )

        return "Direct reply to root content"

    if relationship == "nested_reply_to_comment":
        if parent:
            return (
                f"Reply to @{parent} within a "
                f"discussion thread"
            )

        return "Nested reply within a discussion thread"

    if parent:
        return f"Reply to immediate parent @{parent}"

    return "Comment relationship unavailable"


def present_recent_comments(evidence, limit=DEFAULT_PRESENT_LIMIT):
    """
    Deterministically present a bounded recent-comment evidence packet.
    """

    account = str(evidence.get("account") or "").strip()
    comments = list(evidence.get("comments") or [])

    limit = max(1, min(int(limit), DEFAULT_PRESENT_LIMIT))
    selected = comments[:limit]

    if account:
        heading = (
            f"Here are some of the recent comments retrieved for "
            f"@{account} from Hive's public API."
        )
    else:
        heading = (
            "Here are some of the recent comments retrieved "
            "from Hive's public API."
        )

    if not selected:
        return (
            f"{heading}\n\n"
            "No comments were included in the bounded evidence "
            "returned for this request."
        )

    lines = [heading]

    for index, comment in enumerate(selected, 1):
        lines.append("")
        lines.append(
            f"{index}. **{_relationship_label(comment)}**"
        )
        lines.append(
            f"   Date: {_format_date(comment.get('created'))}"
        )

        title = str(comment.get("title") or "").strip()
        if title:
            lines.append(f"   Title: {title}")

        lines.append(
            f'   Comment: "{_excerpt(comment.get("body_excerpt"))}"'
        )

        url = str(comment.get("url") or "").strip()
        if url:
            lines.append(f"   Link: {url}")

    return "\n".join(lines)
