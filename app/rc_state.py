"""Live Hive Resource Credit state retrieval."""

from app.hive import (
    HiveAccountNotFound,
    HiveError,
    _normalize_username,
    rpc_call,
)


def _required_int(value, field_name):
    """
    Return a required RC numeric field as an integer.

    Boolean values are rejected even though bool is an int subclass.
    """
    if isinstance(value, bool):
        raise HiveError(
            f"Invalid RC numeric state for {field_name}."
        )

    try:
        return int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HiveError(
            f"Invalid RC numeric state for {field_name}."
        ) from exc


def get_resource_credit_state(username):
    """
    Retrieve validated live Resource Credit state for one Hive account.

    This function intentionally exposes the state reported by Hive.
    Regeneration-to-now and time-until-full calculations belong in a
    separate deterministic calculation layer.
    """
    username = _normalize_username(username)

    result = rpc_call(
        "wallet_bridge_api.find_rc_accounts",
        [[[username]]],
    )

    if not isinstance(result, list):
        raise HiveError(
            "Hive returned an unexpected RC response."
        )

    if not result:
        raise HiveAccountNotFound(
            f"Hive RC account @{username} was not found."
        )

    value = result[0]

    if not isinstance(value, dict):
        raise HiveError(
            "Hive returned an unexpected RC response."
        )

    account = value.get("account")

    if not isinstance(account, str) or not account.strip():
        raise HiveError(
            "Hive RC response is missing account identity."
        )

    account = _normalize_username(account)

    if account != username:
        raise HiveError(
            "Hive RC response returned an unexpected account."
        )

    manabar = value.get("rc_manabar")

    if not isinstance(manabar, dict):
        raise HiveError(
            "Hive RC response is missing RC manabar."
        )

    current_mana = _required_int(
        manabar.get("current_mana"),
        "current_mana",
    )
    last_update_time = _required_int(
        manabar.get("last_update_time"),
        "last_update_time",
    )
    max_rc = _required_int(
        value.get("max_rc"),
        "max_rc",
    )
    delegated_rc = _required_int(
        value.get("delegated_rc"),
        "delegated_rc",
    )
    received_delegated_rc = _required_int(
        value.get("received_delegated_rc"),
        "received_delegated_rc",
    )

    if max_rc < 0:
        raise HiveError(
            "Invalid RC numeric state for max_rc."
        )

    return {
        "source": "Hive blockchain RC API",
        "retrieval_type": "resource_credit_state",
        "account": account,
        "current_mana": current_mana,
        "max_rc": max_rc,
        "last_update_time": last_update_time,
        "delegated_rc": delegated_rc,
        "received_delegated_rc": received_delegated_rc,
    }
