from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


class HistoricalCursorStore:
    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self._initialize()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _initialize(self):
        with closing(self._connect()) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS historical_cursors (
                    account TEXT NOT NULL,
                    cursor_author TEXT NOT NULL,
                    cursor_permlink TEXT NOT NULL,
                    cursor_created TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (
                        account,
                        cursor_author,
                        cursor_permlink
                    )
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    historical_cursors_account_created
                ON historical_cursors (
                    account,
                    cursor_created
                )
                """
            )
            connection.commit()

    def save_checkpoint(
        self,
        *,
        account,
        cursor_author,
        cursor_permlink,
        cursor_created,
    ):
        account = str(account).strip().lower()
        cursor_author = str(cursor_author).strip()
        cursor_permlink = str(cursor_permlink).strip()
        cursor_created = str(cursor_created).strip()

        if (
            not account
            or not cursor_author
            or not cursor_permlink
            or not cursor_created
        ):
            raise ValueError(
                "Historical cursor checkpoint fields cannot be empty."
            )

        updated_at = datetime.now(
            timezone.utc
        ).isoformat()

        with closing(self._connect()) as connection:
            connection.execute(
                """
                INSERT INTO historical_cursors (
                    account,
                    cursor_author,
                    cursor_permlink,
                    cursor_created,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT (
                    account,
                    cursor_author,
                    cursor_permlink
                )
                DO UPDATE SET
                    cursor_created = excluded.cursor_created,
                    updated_at = excluded.updated_at
                """,
                (
                    account,
                    cursor_author,
                    cursor_permlink,
                    cursor_created,
                    updated_at,
                ),
            )
            connection.commit()

    def find_checkpoint(
        self,
        *,
        account,
        target_end_time,
    ):
        account = str(account).strip().lower()
        target_end_time = str(target_end_time).strip()

        if not account or not target_end_time:
            return None

        with closing(self._connect()) as connection:
            connection.row_factory = sqlite3.Row

            row = connection.execute(
                """
                SELECT
                    account,
                    cursor_author,
                    cursor_permlink,
                    cursor_created,
                    updated_at
                FROM historical_cursors
                WHERE account = ?
                  AND cursor_created >= ?
                ORDER BY cursor_created ASC
                LIMIT 1
                """,
                (
                    account,
                    target_end_time,
                ),
            ).fetchone()

        if row is None:
            return None

        return dict(row)
