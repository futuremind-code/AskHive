"""Live Hive Resource Credit state retrieval."""

import time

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


RC_REGENERATION_SECONDS = 432000


def calculate_resource_credit_manabar(
    *,
    current_mana,
    max_rc,
    last_update_time,
    now,
):
    """
    Regenerate Hive RC mana to a supplied timestamp.

    The regeneration formula mirrors dhive's RC manabar calculation.
    Percentage is expressed in basis points from 0 through 10000.
    """
    current_mana = _required_int(
        current_mana,
        "current_mana",
    )
    max_rc = _required_int(
        max_rc,
        "max_rc",
    )
    last_update_time = _required_int(
        last_update_time,
        "last_update_time",
    )
    now = _required_int(
        now,
        "now",
    )

    if max_rc < 0:
        raise HiveError(
            "Invalid RC numeric state for max_rc."
        )

    if max_rc == 0:
        return {
            "current_mana": current_mana,
            "max_mana": 0,
            "percentage": 0,
            "seconds_until_full": 0,
        }

    # Avoid regenerating backwards if clocks are skewed.
    elapsed = max(
        0,
        now - last_update_time,
    )

    regenerated_mana = (
        current_mana
        + (
            elapsed
            * max_rc
            / RC_REGENERATION_SECONDS
        )
    )

    # Preserve integer values when the result is exact.
    if regenerated_mana.is_integer():
        regenerated_mana = int(
            regenerated_mana
        )

    percentage = round(
        (
            regenerated_mana
            / max_rc
        )
        * 10000
    )

    percentage = max(
        0,
        min(
            percentage,
            10000,
        ),
    )

    if regenerated_mana >= max_rc:
        seconds_until_full = 0
    else:
        missing_mana = (
            max_rc - regenerated_mana
        )

        seconds_until_full = round(
            (
                missing_mana
                / max_rc
            )
            * RC_REGENERATION_SECONDS
        )

        seconds_until_full = max(
            0,
            seconds_until_full,
        )

    return {
        "current_mana": regenerated_mana,
        "max_mana": max_rc,
        "percentage": percentage,
        "seconds_until_full": seconds_until_full,
    }


def build_current_resource_credit_state(username):
    """
    Retrieve live RC state and regenerate its manabar to the current time.

    calculated_mana mirrors the dhive-compatible regeneration result.
    available_rc is the bounded user-facing amount from zero through max_rc.
    """
    state = get_resource_credit_state(
        username
    )

    now = int(time.time())

    calculated = calculate_resource_credit_manabar(
        current_mana=state["current_mana"],
        max_rc=state["max_rc"],
        last_update_time=state["last_update_time"],
        now=now,
    )

    max_rc = calculated["max_mana"]
    calculated_mana = calculated[
        "current_mana"
    ]

    available_rc = min(
        max(
            calculated_mana,
            0,
        ),
        max_rc,
    )

    # Preserve integer presentation when exact.
    if (
        isinstance(available_rc, float)
        and available_rc.is_integer()
    ):
        available_rc = int(
            available_rc
        )

    seconds_until_full = calculated[
        "seconds_until_full"
    ]

    return {
        "source": state["source"],
        "retrieval_type": state[
            "retrieval_type"
        ],
        "account": state["account"],
        "stored_current_mana": state[
            "current_mana"
        ],
        "last_update_time": state[
            "last_update_time"
        ],
        "calculated_at": now,
        "calculated_mana": calculated_mana,
        "available_rc": available_rc,
        "max_rc": max_rc,
        "percentage": calculated[
            "percentage"
        ],
        "seconds_until_full": seconds_until_full,
        "full_recharge_at": (
            now + seconds_until_full
        ),
        "delegated_rc": state[
            "delegated_rc"
        ],
        "received_delegated_rc": state[
            "received_delegated_rc"
        ],
    }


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
