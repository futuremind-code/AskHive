import re
import threading
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.abuse_protection import protect_chat_requests
from app.agent_graph import Route, route_question
from app.agent_graph_sync import (
    AgentGraphSyncError,
    run_web_graph_sync,
)
from app.account_resolver import resolve_bare_hive_account
from app.rc_state import build_current_resource_credit_state
from app.askhive_identity import (
    find_update,
    is_programmer_question,
    is_updates_question,
    programmer_answer,
    render_recent_updates,
    render_update_details,
    wants_update_details,
)
from app.comment_search import fetch_account_comments
from app.comment_presenter import present_recent_comments
from app.comment_theme_summary import (
    CommentThemeSummaryError,
    build_comment_theme_evidence,
    is_comment_theme_summary_request,
    validate_comment_theme_summary,
)
from app.evidence_plan_constructors import (
    plan_question,
)
from app.evidence_plan_executor import (
    EvidenceExecutionError,
    execute_question_plan,
)
from app.evidence_plan_synthesizer import (
    EvidenceSynthesisError,
    synthesize_active_witness_overview,
    synthesize_witness_plan,
)
from app.evidence_retrieval_adapters import (
    EvidenceAdapterError,
    retrieve_current_witness,
    retrieve_witness_protocol,
)

from app.compound_intent import (
    CompoundIntent,
    detect_compound_intent,
)
from app.corpus_analyzer import (
    CorpusAnalyzerError,
    analyze_account_corpus,
    analyze_account_timeframe,
)
from app.timeframe import parse_timeframe
from app.hive import (
    HiveAccountNotFound,
    HiveError,
    HiveUnavailable,
    build_account_evidence,
    get_hive_witness_state,
)
from app.historical_cursor_cache import HistoricalCursorStore
from app.llm import LLMError, generate
from app.progress_state import ProgressStore
from app.post_search import (
    search_account_posts,
    semantic_search_account_timeframe,
)
from app.semantic_query import extract_semantic_concept
from app.web_search import WebSearchError
from app.tool_agent import (
    ToolAgent,
    ToolAgentError,
    ToolAgentResult,
)


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
HISTORICAL_CURSOR_DB = BASE_DIR / "historical_cursors.sqlite3"
_historical_cursor_store = HistoricalCursorStore(
    HISTORICAL_CURSOR_DB
)

# A Hive account may contain internal periods, but the final character
# captured from natural language must be alphanumeric. This prevents a
# sentence-ending period from becoming part of the username.
USERNAME = r"[a-z](?:[a-z0-9.-]{1,62}[a-z0-9])?"

SESSION_TTL_SECONDS = 60 * 60
MAX_SESSIONS = 1000
MAX_CORPUS_POSTS = 200
MAX_HISTORY_TURNS = 6

ACCOUNT_PATTERNS = (
    re.compile(
        rf"(?<![a-z0-9.-])@({USERNAME})",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\b(?:hive\s+)?account\s+"
        rf"(?:named\s+)?@?({USERNAME})\b",
        re.IGNORECASE,
    ),
    re.compile(
        rf"\bprofile\s+(?:for\s+|of\s+)?"
        rf"@?({USERNAME})\b",
        re.IGNORECASE,
    ),
)

POST_SEARCH_PATTERN = re.compile(
    r"\b("
    r"post|posts|posted|write|writes|writing|"
    r"wrote|written|poem|poems|poetry|"
    r"article|articles|blog|blogs"
    r")\b",
    re.IGNORECASE,
)

COMMENT_SEARCH_PATTERN = re.compile(
    r"\b("
    r"comment|comments|commented|commenting|"
    r"reply|replies|replied|replying"
    r")\b",
    re.IGNORECASE,
)

HISTORICAL_ACCOUNT_PATTERN = re.compile(
    r"\b("
    r"back\s+in|"
    r"back\s+in\s+the\s+year"
    r")\b",
    re.IGNORECASE,
)

FOLLOWUP_REFERENCE_PATTERN = re.compile(
    r"\b("
    r"he|his|him|she|her|hers|they|their|them|"
    r"that account|the account|this account"
    r")\b",
    re.IGNORECASE,
)

CORPUS_ANALYSIS_PATTERN = re.compile(
    r"\b("
    r"analy[sz]e|analysis|personality|patterns?|themes?|"
    r"recurring|writing style|posting history|corpus|"
    r"last\s+\d+\s+posts?|\d+\s+posts?"
    r")\b",
    re.IGNORECASE,
)

POST_COUNT_PATTERN = re.compile(
    r"\b(\d{1,3})\s+posts?\b",
    re.IGNORECASE,
)

_sessions = {}
_sessions_lock = threading.Lock()
_tool_agent = ToolAgent()
_progress_store = ProgressStore(
    ttl_seconds=300,
    max_entries=1000,
)

app = FastAPI(
    title="Ask Hive",
    version="0.0.5",
)


@app.middleware("http")
async def abuse_protection_middleware(request, call_next):
    return await protect_chat_requests(request, call_next)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(
        default=None,
        min_length=16,
        max_length=128,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )
    progress_id: str | None = Field(
        default=None,
        min_length=16,
        max_length=128,
        pattern=r"^[a-zA-Z0-9_-]+$",
    )


def detect_account_username(message):
    for pattern in ACCOUNT_PATTERNS:
        match = pattern.search(message)

        if match:
            return match.group(1).lower()

    return None


def detect_corpus_limit(message):
    match = POST_COUNT_PATTERN.search(message)

    if not match:
        return MAX_CORPUS_POSTS

    return max(1, min(int(match.group(1)), MAX_CORPUS_POSTS))


def is_corpus_analysis_request(message, username):
    if not username:
        return False

    return bool(CORPUS_ANALYSIS_PATTERN.search(message))


def _prune_sessions(now):
    expired = [
        session_id
        for session_id, state in _sessions.items()
        if now - state["updated_at"] > SESSION_TTL_SECONDS
    ]

    for session_id in expired:
        _sessions.pop(session_id, None)

    if len(_sessions) <= MAX_SESSIONS:
        return

    oldest = sorted(
        _sessions.items(),
        key=lambda item: item[1]["updated_at"],
    )

    excess = len(_sessions) - MAX_SESSIONS

    for session_id, _ in oldest[:excess]:
        _sessions.pop(session_id, None)


def get_session_account(session_id):
    if not session_id:
        return None

    now = time.time()

    with _sessions_lock:
        _prune_sessions(now)
        state = _sessions.get(session_id)

        if not state:
            return None

        state["updated_at"] = now
        return state.get("current_account")


def set_session_account(session_id, username):
    if not session_id:
        return

    now = time.time()

    with _sessions_lock:
        _prune_sessions(now)

        state = _sessions.setdefault(
            session_id,
            {
                "current_account": None,
                "history": [],
                "updated_at": now,
            },
        )

        state["current_account"] = username
        state["updated_at"] = now


def get_session_history(session_id):
    if not session_id:
        return []

    now = time.time()

    with _sessions_lock:
        _prune_sessions(now)
        state = _sessions.get(session_id)

        if not state:
            return []

        state["updated_at"] = now

        return [
            dict(message)
            for message in state.get("history", [])
        ]


def append_session_turn(
    session_id,
    user_message,
    assistant_message,
):
    if not session_id:
        return

    user_message = str(user_message).strip()
    assistant_message = str(assistant_message).strip()

    if not user_message or not assistant_message:
        return

    now = time.time()

    with _sessions_lock:
        _prune_sessions(now)

        state = _sessions.setdefault(
            session_id,
            {
                "current_account": None,
                "history": [],
                "updated_at": now,
            },
        )

        history = state.setdefault("history", [])

        history.append({
            "role": "user",
            "content": user_message,
        })
        history.append({
            "role": "assistant",
            "content": assistant_message,
        })

        max_messages = MAX_HISTORY_TURNS * 2

        if len(history) > max_messages:
            del history[:-max_messages]

        state["updated_at"] = now


def present_resource_credit_state(state):
    account = state["account"]
    available_rc = state["available_rc"]
    max_rc = state["max_rc"]
    percentage = state["percentage"] / 100
    seconds_until_full = state[
        "seconds_until_full"
    ]

    lines = [
        f"@{account} Resource Credits",
        "",
        f"- Available now: {percentage:.2f}%",
        f"- Available RC: {available_rc:,.0f}",
        f"- Maximum RC: {max_rc:,}",
    ]

    if seconds_until_full == 0:
        lines.append(
            "- Fully recharged: Yes"
        )
    else:
        days, remainder = divmod(
            seconds_until_full,
            86400,
        )
        hours, remainder = divmod(
            remainder,
            3600,
        )
        minutes, seconds = divmod(
            remainder,
            60,
        )

        parts = []

        if days:
            parts.append(f"{days}d")
        if hours:
            parts.append(f"{hours}h")
        if minutes:
            parts.append(f"{minutes}m")
        if seconds or not parts:
            parts.append(f"{seconds}s")

        lines.append(
            "- Time until full: "
            + " ".join(parts)
        )

    lines.extend([
        f"- Delegated RC: {state['delegated_rc']:,}",
        (
            "- Received delegated RC: "
            f"{state['received_delegated_rc']:,}"
        ),
        "",
        "Live data: Hive RC API",
    ])

    return "\n".join(lines)

def is_account_rc_state_request(message, username):
    """
    Return True only for account-specific live Resource Credit state.

    General questions about how Resource Credits work remain on the
    static protocol evidence path.
    """
    if not username:
        return False

    normalized = " ".join(
        str(message).strip().lower().replace("-", " ").split()
    )

    if not normalized:
        return False

    has_rc_term = any(
        phrase in normalized
        for phrase in (
            "resource credit",
            "resource credits",
            " rc ",
            "rc balance",
            "rc mana",
            "rc manabar",
        )
    )

    if not has_rc_term:
        return False

    has_state_intent = any(
        phrase in normalized
        for phrase in (
            "how much",
            "how many",
            "current",
            "balance",
            "available",
            "recharge",
            "regenerate",
            "until full",
            "fully recharged",
        )
    )

    return has_state_intent


CONVERSATION_COMMENT_PATTERN = re.compile(
    r"\b(?:"
    r"talking\s+to\s+people|"
    r"discussing\s+with\s+people|"
    r"conversations?\s+has\b|"
    r"been\s+having\s+conversations?"
    r")\b",
    re.IGNORECASE,
)


def is_account_comment_request(message, username):
    if not username:
        return False

    return bool(
        COMMENT_SEARCH_PATTERN.search(message)
        or CONVERSATION_COMMENT_PATTERN.search(message)
    )


def is_account_post_followup(message, current_account):
    if not current_account:
        return False

    return bool(
        POST_SEARCH_PATTERN.search(message)
        and FOLLOWUP_REFERENCE_PATTERN.search(message)
    )


def is_account_timeframe_request(message, username):
    if not username:
        return False

    if parse_timeframe(message) is None:
        return False

    return bool(
        POST_SEARCH_PATTERN.search(message)
        or HISTORICAL_ACCOUNT_PATTERN.search(message)
    )


def is_account_semantic_timeframe_request(
    message,
    username,
):
    if not username:
        return False

    if not POST_SEARCH_PATTERN.search(message):
        return False

    if parse_timeframe(message) is None:
        return False

    return bool(
        extract_semantic_concept(message)
    )


def timeframe_analysis_mode(message):
    if CORPUS_ANALYSIS_PATTERN.search(message):
        return "analysis"

    return "content"


def build_post_search_evidence(username, message):
    result = search_account_posts(
        username,
        message,
        max_scan=200,
        max_results=5,
    )

    return {
        "source": "Hive blockchain public API",
        "retrieval_type": "account_post_search",
        "account": username,
        "search_query": message,
        "search_terms": result["terms"],
        "posts_scanned": result["posts_scanned"],
        "matches_found": result["matches_found"],
        "matching_posts": result["matches"],
    }


def build_semantic_timeframe_evidence(
    username,
    message,
):
    timeframe = parse_timeframe(message)
    concept = extract_semantic_concept(message)

    if timeframe is None:
        raise ValueError(
            "The question does not contain a supported timeframe."
        )

    if not concept:
        raise ValueError(
            "The question does not contain a semantic search concept."
        )

    result = semantic_search_account_timeframe(
        username,
        concept,
        start_time=timeframe["start_time"],
        end_time=timeframe["end_time"],
        max_scan=33000,
        max_candidates=500,
        max_results=5,
        cursor_store=_historical_cursor_store,
    )

    matching_posts = []

    for post in result["matches"]:
        matching_posts.append({
            "author": post.get("author"),
            "title": post.get("title"),
            "created": post.get("created"),
            "community": post.get("community"),
            "body_excerpt": post.get("body_excerpt"),
            "url": post.get("url"),
        })

    return {
        "source": result["source"],
        "retrieval_type": "account_timeframe_semantic_search",
        "account": username,
        "timeframe": timeframe["matched_text"],
        "semantic_concept": concept,
        "requested_start_time": result["requested_start_time"],
        "requested_end_time": result["requested_end_time"],
        "posts_scanned": result["posts_scanned"],
        "candidate_posts": result["candidate_posts"],
        "coverage_complete": result["coverage_complete"],
        "matches_found": result["matches_found"],
        "matching_posts": matching_posts,
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "service": "ask-hive",
        "version": "0.0.5",
        "corpus_analysis": True,
        "max_corpus_posts": MAX_CORPUS_POSTS,
    }


@app.get("/api/progress/{progress_id}")
def progress(progress_id: str):
    try:
        state = _progress_store.get(progress_id)
    except ValueError:
        return {
            "status": "not_found",
        }

    if state is None:
        return {
            "status": "not_found",
        }

    return state


def answer_question(
    message,
    session_id=None,
    progress_id=None,
):
    """
    Run the shared Ask Hive question-answering engine.

    This boundary is transport-agnostic so it can be used by the
    FastAPI website, Discord, and other future adapters.
    """

    message = str(message).strip()
    history = get_session_history(session_id)

    progress_callback = None

    if progress_id:
        _progress_store.create(progress_id)

        def progress_callback(stage, current, total):
            _progress_store.update(
                progress_id,
                stage=stage,
                current=current,
                total=total,
            )

    if not message:
        return {
            "status": "error",
            "answer": "Please enter a question.",
        }

    # Ask Hive's own identity and product history are canonical,
    # deterministic knowledge. Resolve them before Hive/web routing.
    if is_programmer_question(message):
        answer = programmer_answer()

        append_session_turn(
            session_id,
            message,
            answer,
        )

        return {
            "status": "ok",
            "grounded": False,
            "retrieval_type": "askhive_identity",
            "answer": answer,
        }

    update = find_update(message)

    if update is not None and wants_update_details(message):
        answer = render_update_details(update)

        append_session_turn(
            session_id,
            message,
            answer,
        )

        return {
            "status": "ok",
            "grounded": False,
            "retrieval_type": "askhive_update_details",
            "answer": answer,
        }

    if is_updates_question(message):
        answer = render_recent_updates()

        append_session_turn(
            session_id,
            message,
            answer,
        )

        return {
            "status": "ok",
            "grounded": False,
            "retrieval_type": "askhive_updates",
            "answer": answer,
        }

    compound_intent = detect_compound_intent(message)

    if (
        compound_intent
        == CompoundIntent.HIVE_RC_AND_WEB_COMPARISON
    ):
        try:
            if progress_callback:
                progress_callback(
                    "retrieving",
                    0,
                    0,
                )

            protocol_result = _tool_agent.answer(
                "How do Hive Resource Credits work?",
                history=[],
            )

            web_question = (
                "Research Ethereum's transaction fee and gas "
                "model using official ethereum.org documentation. "
                "Inspect the source material itself and explain "
                "how transaction access is paid for."
            )

            web_result = run_web_graph_sync(
                web_question,
                progress=progress_callback,
            )

            answer = (
                "## Hive protocol facts\n\n"
                f"{protocol_result.answer}\n\n"
                "## External blockchain research\n\n"
                f"{web_result.answer}"
            )

            tools_used = list(
                dict.fromkeys([
                    *protocol_result.tools_used,
                    *web_result.tools_used,
                ])
            )

            append_session_turn(
                session_id,
                message,
                answer,
            )

            if progress_id:
                _progress_store.complete(progress_id)

            return {
                "status": "ok",
                "grounded": True,
                "retrieval_type": (
                    "mixed_hive_web_evidence"
                ),
                "tools_used": tools_used,
                "answer": answer,
            }
        except (
            ToolAgentError,
            AgentGraphSyncError,
            WebSearchError,
            ValueError,
        ):
            if progress_id:
                _progress_store.fail(progress_id)

            return {
                "status": "error",
                "grounded": False,
                "retrieval_type": (
                    "mixed_hive_web_evidence"
                ),
                "answer": (
                    "Ask Hive could not complete that combined "
                    "Hive and external research request right now."
                ),
            }

    if (
        compound_intent
        == CompoundIntent.LIVE_WITNESS_AND_PROTOCOL
    ):
        try:
            if progress_callback:
                progress_callback(
                    "retrieving",
                    0,
                    0,
                )

            planned_result = None

            try:
                witness_plan = plan_question(
                    message
                )

                if witness_plan is not None:
                    witness_bundles = (
                        execute_question_plan(
                            witness_plan,
                            current_witness_executor=(
                                retrieve_current_witness
                            ),
                            witness_protocol_executor=(
                                retrieve_witness_protocol
                            ),
                            active_witnesses_executor=(
                                retrieve_current_witness
                            ),
                        )
                    )

                    planned_need_ids = tuple(
                        need.need_id
                        for need
                        in witness_plan.evidence_needs
                    )

                    if planned_need_ids == (
                        "active_witnesses",
                        "witness_protocol",
                    ):
                        planned_result = (
                            synthesize_active_witness_overview(
                                witness_plan,
                                witness_bundles,
                            )
                        )
                    elif planned_need_ids == (
                        "current_witness",
                        "witness_protocol",
                    ):
                        planned_result = (
                            synthesize_witness_plan(
                                witness_plan,
                                witness_bundles,
                            )
                        )
            except (
                EvidenceExecutionError,
                EvidenceAdapterError,
                EvidenceSynthesisError,
                ValueError,
            ):
                planned_result = None

            if planned_result is not None:
                answer = planned_result.answer

                append_session_turn(
                    session_id,
                    message,
                    answer,
                )

                if progress_id:
                    _progress_store.complete(
                        progress_id
                    )

                return {
                    "status": "ok",
                    "grounded": (
                        planned_result.grounded
                    ),
                    "retrieval_type": (
                        "compound_hive_evidence"
                    ),
                    "tools_used": list(
                        planned_result.tools_used
                    ),
                    "answer": answer,
                }

            witness_state = get_hive_witness_state()

            protocol_result = _tool_agent.answer(
                "What does a Hive witness do?",
                history=[],
            )

            dynamic = witness_state.get(
                "dynamic_global_properties",
                {},
            )
            current_witness = str(
                dynamic.get("current_witness") or ""
            ).strip()

            if current_witness:
                live_answer = (
                    "The current Hive block producer is "
                    f"@{current_witness}."
                )
            else:
                live_answer = (
                    "The live Hive state did not identify "
                    "the current block producer."
                )

            answer = (
                f"{live_answer}\n\n"
                f"{protocol_result.answer}"
            )

            append_session_turn(
                session_id,
                message,
                answer,
            )

            return {
                "status": "ok",
                "grounded": True,
                "retrieval_type": "compound_hive_evidence",
                "tools_used": [
                    "get_current_hive_witness_state",
                    *protocol_result.tools_used,
                ],
                "answer": answer,
            }
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "retrieval_type": "compound_hive_evidence",
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, ToolAgentError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "retrieval_type": "compound_hive_evidence",
                "answer": (
                    "Ask Hive could not complete that combined "
                    "Hive request right now."
                ),
            }

    explicit_username = detect_account_username(message)
    current_account = get_session_account(session_id)

    bare_username = None

    if explicit_username is None:
        try:
            bare_username = resolve_bare_hive_account(
                message
            )
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }

    username = (
        explicit_username
        or bare_username
        or current_account
    )

    if explicit_username or bare_username:
        set_session_account(
            session_id,
            username,
        )

    if (
        compound_intent
        == CompoundIntent.LIVE_ACCOUNT_RC_AND_PROTOCOL
    ):
        try:
            if progress_callback:
                progress_callback(
                    "retrieving",
                    0,
                    0,
                )

            rc_state = build_current_resource_credit_state(
                username
            )

            protocol_result = _tool_agent.answer(
                "What causes Resource Credits to recover?",
                history=[],
            )

            live_answer = present_resource_credit_state(
                rc_state
            )

            answer = (
                f"{live_answer}\n\n"
                f"{protocol_result.answer}"
            )

            append_session_turn(
                session_id,
                message,
                answer,
            )

            return {
                "status": "ok",
                "grounded": True,
                "account": username,
                "retrieval_type": "compound_hive_evidence",
                "tools_used": [
                    "get_hive_resource_credits",
                    *protocol_result.tools_used,
                ],
                "answer": answer,
            }
        except HiveAccountNotFound:
            return {
                "status": "ok",
                "grounded": True,
                "account": username,
                "retrieval_type": "compound_hive_evidence",
                "tools_used": [
                    "get_hive_resource_credits",
                ],
                "answer": (
                    f"I could not find Resource Credit state "
                    f"for @{username}."
                ),
            }
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "compound_hive_evidence",
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, ToolAgentError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "compound_hive_evidence",
                "answer": (
                    "Ask Hive could not complete that combined "
                    "Resource Credit request right now."
                ),
            }

    if is_account_rc_state_request(
        message,
        username,
    ):
        try:
            if progress_callback:
                progress_callback(
                    "retrieving",
                    0,
                    0,
                )

            rc_state = build_current_resource_credit_state(
                username
            )
        except HiveAccountNotFound:
            return {
                "status": "ok",
                "grounded": True,
                "account": username,
                "retrieval_type": "resource_credit_state",
                "answer": (
                    f"I could not find Resource Credit state "
                    f"for @{username}."
                ),
            }
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "resource_credit_state",
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "resource_credit_state",
                "answer": (
                    "Ask Hive could not retrieve that account's "
                    "Resource Credit state right now."
                ),
            }

        answer = present_resource_credit_state(
            rc_state
        )

        append_session_turn(
            session_id,
            message,
            answer,
        )

        return {
            "status": "ok",
            "grounded": True,
            "account": username,
            "retrieval_type": "resource_credit_state",
            "tools_used": [
                "get_hive_resource_credits",
            ],
            "answer": answer,
        }

    # Semantic timeframe requests are more specific than ordinary
    # timeframe summaries and should be resolved first.
    if is_account_semantic_timeframe_request(message, username):
        try:
            evidence = build_semantic_timeframe_evidence(
                username,
                message,
            )
            answer = generate(
                message,
                evidence=evidence,
                history=history,
            )
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "account_timeframe_semantic_search",
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, LLMError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "account_timeframe_semantic_search",
                "answer": (
                    "Ask Hive could not complete that semantic "
                    "historical search right now."
                ),
            }

        append_session_turn(
            session_id,
            message,
            answer,
        )

        return {
            "status": "ok",
            "grounded": True,
            "account": username,
            "retrieval_type": "account_timeframe_semantic_search",
            "timeframe": evidence["timeframe"],
            "semantic_concept": evidence["semantic_concept"],
            "posts_scanned": evidence["posts_scanned"],
            "candidate_posts": evidence["candidate_posts"],
            "matches_found": evidence["matches_found"],
            "coverage_complete": evidence["coverage_complete"],
            "answer": answer,
        }

    # Time-aware post-history requests must be checked before both
    # ordinary corpus analysis and the explicit-account summary route.
    if is_account_timeframe_request(message, username):
        try:
            result = analyze_account_timeframe(
                username,
                message,
                batch_size=20,
                progress=progress_callback,
                mode=timeframe_analysis_mode(message),
                cursor_store=_historical_cursor_store,
            )
        except HiveUnavailable:
            if progress_id:
                _progress_store.fail(progress_id)

            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "account_timeframe_analysis",
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, CorpusAnalyzerError, ValueError):
            if progress_id:
                _progress_store.fail(progress_id)

            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "account_timeframe_analysis",
                "answer": (
                    "Ask Hive could not completely retrieve and "
                    "analyze that requested timeframe right now."
                ),
            }

        append_session_turn(
            session_id,
            message,
            result["answer"],
        )

        if progress_id:
            _progress_store.complete(progress_id)

        return {
            "status": "ok",
            "grounded": True,
            "account": username,
            "retrieval_type": "account_timeframe_analysis",
            "timeframe": result["timeframe_text"],
            "requested_start_time": result["requested_start_time"],
            "requested_end_time": result["requested_end_time"],
            "posts_scanned": result["posts_scanned"],
            "retrieved_posts": result["retrieved_posts"],
            "coverage_complete": result["coverage_complete"],
            "oldest_post_date": result["oldest_post_date"],
            "newest_post_date": result["newest_post_date"],
            "answer": result["answer"],
        }

    # Corpus analysis must be checked before the ordinary explicit-account
    # summary route, otherwise requests mentioning @account are reduced to
    # the five-post summary evidence packet.
    if is_corpus_analysis_request(message, username):
        limit = detect_corpus_limit(message)

        try:
            result = analyze_account_corpus(
                username,
                message,
                limit=limit,
                batch_size=20,
                progress=progress_callback,
            )
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "corpus_analysis",
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, CorpusAnalyzerError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "account": username,
                "retrieval_type": "corpus_analysis",
                "answer": (
                    "Ask Hive could not complete that post-history "
                    "analysis right now."
                ),
            }

        append_session_turn(
            session_id,
            message,
            result["answer"],
        )

        return {
            "status": "ok",
            "grounded": True,
            "account": username,
            "retrieval_type": "corpus_analysis",
            "requested_posts": result["requested_posts"],
            "retrieved_posts": result["retrieved_posts"],
            "batch_count": result["batch_count"],
            "oldest_post_date": result["oldest_post_date"],
            "newest_post_date": result["newest_post_date"],
            "answer": result["answer"],
        }

    evidence = None
    retrieval_type = None

    if is_account_comment_request(message, username):
        try:
            evidence = fetch_account_comments(
                username,
                limit=20,
            )
            retrieval_type = "account_comments"
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not retrieve that account's "
                    "comments right now."
                ),
            }

    elif explicit_username:
        try:
            evidence = build_account_evidence(explicit_username)
            retrieval_type = "account_summary"
        except HiveAccountNotFound:
            return {
                "status": "ok",
                "grounded": True,
                "account": explicit_username,
                "answer": (
                    f"I could not find a Hive account named "
                    f"@{explicit_username}."
                ),
            }
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except (HiveError, ValueError):
            return {
                "status": "error",
                "grounded": False,
                "answer": "Ask Hive could not retrieve that Hive account.",
            }

    elif is_account_post_followup(message, current_account):
        username = current_account

        try:
            evidence = build_post_search_evidence(username, message)
            retrieval_type = "account_post_search"
        except ValueError:
            return {
                "status": "ok",
                "grounded": True,
                "account": username,
                "answer": (
                    "I know which Hive account you mean, but I "
                    "could not identify a specific post topic to search for."
                ),
            }
        except HiveUnavailable:
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not reach the Hive blockchain "
                    "right now. Please try again shortly."
                ),
            }
        except HiveError:
            return {
                "status": "error",
                "grounded": False,
                "answer": (
                    "Ask Hive could not search that account's posts right now."
                ),
            }

    try:
        if (
            evidence is not None
            and retrieval_type == "account_comments"
        ):
            result_retrieval_type = retrieval_type

            if is_comment_theme_summary_request(message):
                try:
                    theme_evidence = (
                        build_comment_theme_evidence(
                            evidence
                        )
                    )

                    answer = generate(
                        message,
                        evidence=theme_evidence,
                        history=history,
                    )

                    try:
                        answer = validate_comment_theme_summary(
                            answer,
                            evidence,
                        )
                    except CommentThemeSummaryError:
                        required_opening = theme_evidence[
                            "required_opening"
                        ]

                        correction_message = (
                            f"{message}\n\n"
                            "CORRECTION REQUIRED:\n"
                            "Your previous summary violated the "
                            "bounded-evidence response contract. "
                            "Rewrite the answer using only the supplied "
                            "comment excerpts. "
                            f"{required_opening} "
                            "Then provide a short list of recent themes "
                            "directly supported by those excerpts. "
                            "Do not describe the account's main, usual, "
                            "permanent, or complete interests. "
                            "Do not add an account-level personality or "
                            "engagement conclusion."
                        )

                        answer = generate(
                            correction_message,
                            evidence=theme_evidence,
                            history=[],
                        )

                        answer = validate_comment_theme_summary(
                            answer,
                            evidence,
                        )

                    result_retrieval_type = (
                        "account_comment_themes"
                    )
                except (
                    CommentThemeSummaryError,
                    LLMError,
                ):
                    answer = present_recent_comments(
                        evidence,
                        limit=5,
                    )
            else:
                answer = present_recent_comments(
                    evidence,
                    limit=5,
                )

            append_session_turn(
                session_id,
                message,
                answer,
            )

            return {
                "status": "ok",
                "grounded": True,
                "account": username,
                "retrieval_type": result_retrieval_type,
                "answer": answer,
            }

        if evidence is not None:
            if progress_callback:
                progress_callback(
                    "synthesizing",
                    0,
                    0,
                )

            answer = generate(
                message,
                evidence=evidence,
                history=history,
            )

            result = ToolAgentResult(
                answer=answer,
                grounded=True,
                retrieval_type=retrieval_type,
                tools_used=(),
                account=username,
            )
        else:
            route = route_question(message)

            if route.route == Route.WEB_SEARCH:
                result = run_web_graph_sync(
                    message,
                    progress=progress_callback,
                )
            else:
                if progress_callback:
                    progress_callback(
                        "analyzing",
                        0,
                        0,
                    )

                result = _tool_agent.answer(
                    message,
                    history=history,
                )
    except HiveUnavailable:
        return {
            "status": "error",
            "grounded": False,
            "answer": (
                "Ask Hive could not reach the Hive blockchain "
                "right now. Please try again shortly."
            ),
        }
    except HiveAccountNotFound:
        return {
            "status": "ok",
            "grounded": True,
            "answer": "I could not find that Hive account.",
        }
    except WebSearchError:
        return {
            "status": "error",
            "grounded": False,
            "retrieval_type": "web_search",
            "answer": (
                "Ask Hive could not reach web search right now. "
                "Please try again shortly."
            ),
        }
    except (HiveError, ToolAgentError, ValueError):
        return {
            "status": "error",
            "grounded": False,
            "answer": (
                "Ask Hive could not complete that grounded "
                "request right now."
            ),
        }
    except LLMError:
        return {
            "status": "error",
            "grounded": False,
            "answer": (
                "Ask Hive's local AI is temporarily unavailable. "
                "Please try again shortly."
            ),
        }
    except Exception:
        return {
            "status": "error",
            "grounded": False,
            "answer": (
                "Ask Hive encountered an unexpected error. "
                "Please try again shortly."
            ),
        }

    append_session_turn(
        session_id,
        message,
        result.answer,
    )

    return {
        "status": "ok",
        "grounded": result.grounded,
        "account": result.account or username,
        "retrieval_type": result.retrieval_type,
        "tools_used": list(result.tools_used),
        "answer": result.answer,
    }


@app.post("/api/chat")
def chat(request: ChatRequest):
    """Adapt a validated HTTP chat request to the shared engine."""

    return answer_question(
        request.message,
        session_id=request.session_id,
        progress_id=request.progress_id,
    )


@app.get(
    "/assets/futuremind-profile.jpg",
    include_in_schema=False,
)
def futuremind_profile_image():
    return FileResponse(
        STATIC_DIR
        / "assets"
        / "futuremind-profile.jpg",
        media_type="image/jpeg",
    )


@app.get(
    "/assets/hive-mark.svg",
    include_in_schema=False,
)
def hive_mark():
    return FileResponse(
        STATIC_DIR / "assets" / "hive-mark.svg",
        media_type="image/svg+xml",
    )


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
