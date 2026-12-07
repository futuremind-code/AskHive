import html
import json
import os
import urllib.error
import urllib.request


DEFAULT_HIVE_NODES = (
    "https://api.hive.blog",
    "https://api.deathwing.me",
    "https://anyx.io",
)

DEFAULT_TIMEOUT = 8
MAX_POSTS = 5
MAX_BODY_CHARS = 1200


class HiveError(RuntimeError):
    pass


class HiveUnavailable(HiveError):
    pass


class HiveAccountNotFound(HiveError):
    pass


def _nodes():
    configured = os.environ.get("ASKHIVE_HIVE_NODES", "").strip()

    if not configured:
        return DEFAULT_HIVE_NODES

    nodes = tuple(
        node.strip().rstrip("/")
        for node in configured.split(",")
        if node.strip()
    )

    return nodes or DEFAULT_HIVE_NODES


def _normalize_username(username):
    username = username.strip().lower()

    if username.startswith("@"):
        username = username[1:]

    if not username:
        raise ValueError("Hive username is empty.")

    allowed = set(
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
        "-."
    )

    if any(char not in allowed for char in username):
        raise ValueError("Invalid Hive username.")

    if len(username) > 64:
        raise ValueError("Invalid Hive username.")

    return username


def rpc_call(method, params, timeout=DEFAULT_TIMEOUT):
    """
    Perform one read-only Hive JSON-RPC request.

    Nodes are tried in order. A network failure, HTTP failure,
    invalid JSON response, RPC error, or missing result causes
    fallback to the next node.
    """

    payload = {
        "jsonrpc": "2.0",
        "method": method,
        "params": params,
        "id": 1,
    }

    encoded = json.dumps(payload).encode("utf-8")
    errors = []

    for node in _nodes():
        request = urllib.request.Request(
            node,
            data=encoded,
            headers={
                "Content-Type": "application/json",
                "User-Agent": "AskHive/0.1",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=timeout,
            ) as response:
                raw = response.read().decode("utf-8")

            data = json.loads(raw)

            if "error" in data:
                raise HiveError(
                    f"RPC error from {node}: "
                    f"{data['error']}"
                )

            if "result" not in data:
                raise HiveError(
                    f"Hive node {node} returned no result."
                )

            return data["result"]

        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            json.JSONDecodeError,
            HiveError,
        ) as exc:
            errors.append(
                f"{node}: {type(exc).__name__}: {exc}"
            )

    detail = " | ".join(errors)

    raise HiveUnavailable(
        "No configured Hive API node completed "
        f"the request. {detail}"
    )


def get_account(username):
    username = _normalize_username(username)

    account = rpc_call(
        "wallet_bridge_api.get_account",
        [[username]],
    )

    if account is None:
        raise HiveAccountNotFound(
            f"Hive account @{username} was not found."
        )

    return account


def get_recent_posts(username, limit=MAX_POSTS):
    username = _normalize_username(username)

    limit = max(1, min(int(limit), MAX_POSTS))

    result = rpc_call(
        "bridge.get_account_posts",
        {
            "sort": "posts",
            "account": username,
            "limit": limit,
        },
    )

    if not isinstance(result, list):
        raise HiveError(
            "Hive returned an unexpected posts response."
        )

    return result[:limit]


def _parse_profile(account):
    candidates = (
        account.get("posting_json_metadata"),
        account.get("json_metadata"),
    )

    for raw in candidates:
        if not raw:
            continue

        try:
            data = json.loads(raw)

            profile = data.get("profile")

            if isinstance(profile, dict):
                return {
                    "display_name": profile.get("name"),
                    "about": profile.get("about"),
                    "location": profile.get("location"),
                    "website": profile.get("website"),
                }

        except (
            json.JSONDecodeError,
            TypeError,
            AttributeError,
        ):
            continue

    return {}


def _asset_string(asset):
    """
    Convert Hive's structured asset objects into readable text.

    Example:
    {"amount": "1005", "precision": 3, ...}
    becomes:
    1.005
    """

    if not isinstance(asset, dict):
        return str(asset)

    amount = asset.get("amount")
    precision = asset.get("precision")

    if amount is None or precision is None:
        return str(asset)

    try:
        precision = int(precision)
        amount = int(amount)
    except (TypeError, ValueError):
        return str(asset)

    sign = "-" if amount < 0 else ""
    digits = str(abs(amount))

    if precision == 0:
        return f"{sign}{digits}"

    digits = digits.zfill(precision + 1)

    whole = digits[:-precision]
    fraction = digits[-precision:]

    return f"{sign}{whole}.{fraction}"
def _clean_post_body(body):
    if not body:
        return ""

    text = html.unescape(str(body))
    output = []

    for raw_line in text.splitlines():
        line = raw_line.strip()

        if not line:
            output.append("")
            continue

        lower = line.lower()

        if lower in ("<center>", "</center>", "---"):
            continue

        if line.startswith("!["):
            continue

        if line.startswith("http"):
            continue

        output.append(line)

    cleaned = "\n".join(output)

    while "\n\n\n" in cleaned:
        cleaned = cleaned.replace("\n\n\n", "\n\n")

    cleaned = cleaned.strip()

    if len(cleaned) > MAX_BODY_CHARS:
        cleaned = cleaned[:MAX_BODY_CHARS].rstrip() + "..."

    return cleaned

def _clean_post(post):
    body = post.get("body") or ""
    body = _clean_post_body(
        post.get("body") or ""
    )
    if len(body) > MAX_BODY_CHARS:
        body = body[:MAX_BODY_CHARS].rstrip() + "..."

    author = post.get("author")
    permlink = post.get("permlink")

    url = None

    if author and permlink:
        url = (
            f"https://hive.blog/@{author}/{permlink}"
        )

    return {
        "author": author,
        "title": post.get("title"),
        "created": post.get("created"),
        "community": post.get("community_title"),
        "body_excerpt": body,
        "url": url,
    }


def build_account_evidence(username):
    username = _normalize_username(username)

    account = get_account(username)

    try:
        posts = get_recent_posts(
            username,
            limit=MAX_POSTS,
        )
    except HiveError:
        # Account evidence remains useful even if the
        # optional posts lookup is temporarily unavailable.
        posts = []

    profile = _parse_profile(account)

    evidence = {
        "source": "Hive blockchain public API",
        "retrieved_account": username,
        "account": {
            "name": account.get("name"),
            "created": account.get("created"),
            "profile": profile,
            "post_count": account.get("post_count"),
            "can_vote": account.get("can_vote"),
            "last_post": account.get("last_post"),
            "last_root_post": account.get(
                "last_root_post"
            ),
            "last_vote_time": account.get(
                "last_vote_time"
            ),
            "hive_balance": _asset_string(
                account.get("balance")
            ),
            "hbd_balance": _asset_string(
                account.get("hbd_balance")
            ),
            "vesting_shares": _asset_string(
                account.get("vesting_shares")
            ),
            "delegated_vesting_shares": _asset_string(
                account.get(
                    "delegated_vesting_shares"
                )
            ),
            "received_vesting_shares": _asset_string(
                account.get(
                    "received_vesting_shares"
                )
            ),
            "pending_claimed_accounts": account.get(
                "pending_claimed_accounts"
            ),
        },
        "recent_posts": [
            _clean_post(post)
            for post in posts
        ],
    }

    return evidence


def get_hive_witness_state():
    """
    Retrieve compact, current witness-related state from Hive.

    This is read-only evidence from configured Hive JSON-RPC nodes.
    It intentionally returns raw chain state without adding explanatory
    claims about witness voting or governance.
    """

    dynamic = rpc_call(
        "condenser_api.get_dynamic_global_properties",
        [],
    )

    schedule = rpc_call(
        "condenser_api.get_witness_schedule",
        [],
    )

    active_witnesses = rpc_call(
        "condenser_api.get_active_witnesses",
        [],
    )

    if not isinstance(dynamic, dict):
        raise HiveError(
            "Unexpected dynamic global properties response."
        )

    if not isinstance(schedule, dict):
        raise HiveError(
            "Unexpected witness schedule response."
        )

    if not isinstance(active_witnesses, list):
        raise HiveError(
            "Unexpected active witnesses response."
        )

    return {
        "source": "Hive blockchain public API",
        "retrieval_type": "witness_state",
        "dynamic_global_properties": {
            "head_block_number": dynamic.get("head_block_number"),
            "head_block_id": dynamic.get("head_block_id"),
            "time": dynamic.get("time"),
            "current_witness": dynamic.get("current_witness"),
            "last_irreversible_block_num": dynamic.get(
                "last_irreversible_block_num"
            ),
            "participation_count": dynamic.get("participation_count"),
            "recent_slots_filled": dynamic.get("recent_slots_filled"),
        },
        "witness_schedule": {
            "current_virtual_time": schedule.get(
                "current_virtual_time"
            ),
            "next_shuffle_block_num": schedule.get(
                "next_shuffle_block_num"
            ),
            "current_shuffled_witnesses": schedule.get(
                "current_shuffled_witnesses"
            ),
            "num_scheduled_witnesses": schedule.get(
                "num_scheduled_witnesses"
            ),
            "max_voted_witnesses": schedule.get(
                "max_voted_witnesses"
            ),
            "max_miner_witnesses": schedule.get(
                "max_miner_witnesses"
            ),
            "max_runner_witnesses": schedule.get(
                "max_runner_witnesses"
            ),
        },
        "active_witnesses": active_witnesses,
    }
