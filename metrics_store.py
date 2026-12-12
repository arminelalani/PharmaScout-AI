
import sqlite3

from pathlib import Path
from contextlib import closing


class MetricsStore:

    def __init__(self, db_path):

        self.db_path = str(db_path)

        Path(self.db_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS llm_events (
                        thread_id TEXT NOT NULL,
                        event_id TEXT NOT NULL,
                        model_id TEXT,
                        status TEXT NOT NULL,
                        input_tokens INTEGER DEFAULT 0,
                        output_tokens INTEGER DEFAULT 0,
                        missing_usage INTEGER DEFAULT 0,
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP,

                        PRIMARY KEY (thread_id, event_id)
                    )
                """)

    def record(
        self,
        thread_id,
        event_id,
        model_id,
        status,
        input_tokens=0,
        output_tokens=0,
        missing_usage=False
    ):

        if status not in ("completed", "failed"):
            raise ValueError("Invalid event status")

        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Invalid token count")

        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:

                conn.execute("""
                    INSERT INTO llm_events (
                        thread_id,
                        event_id,
                        model_id,
                        status,
                        input_tokens,
                        output_tokens,
                        missing_usage
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)

                    ON CONFLICT(thread_id, event_id)
                    DO NOTHING
                """, (
                    str(thread_id),
                    str(event_id),
                    model_id,
                    status,
                    int(input_tokens),
                    int(output_tokens),
                    int(missing_usage)
                ))

    def summary(self, thread_id):

        with closing(sqlite3.connect(self.db_path)) as conn:

            conn.row_factory = sqlite3.Row

            row = conn.execute("""
                SELECT
                    COUNT(*) AS llm_calls,

                    COALESCE(
                        SUM(status = 'completed'), 0
                    ) AS completed_calls,

                    COALESCE(
                        SUM(status = 'failed'), 0
                    ) AS failed_calls,

                    COALESCE(
                        SUM(input_tokens), 0
                    ) AS input_tokens,

                    COALESCE(
                        SUM(output_tokens), 0
                    ) AS output_tokens,

                    COALESCE(
                        SUM(missing_usage), 0
                    ) AS calls_missing_usage

                FROM llm_events
                WHERE thread_id = ?
            """, (str(thread_id),)).fetchone()

            result = dict(row)

        result["total_tokens"] = (
            result["input_tokens"]
            + result["output_tokens"]
        )

        return result
    
    def record_runtime(
        self,
        thread_id,
        attempt_id,
        runtime_seconds
    ):

        if runtime_seconds < 0:
            raise ValueError("Invalid runtime")

        with closing(sqlite3.connect(self.db_path)) as conn:
            with conn:

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS run_attempts (
                        thread_id TEXT NOT NULL,
                        attempt_id TEXT NOT NULL,
                        runtime_seconds REAL NOT NULL,

                        PRIMARY KEY (
                            thread_id,
                            attempt_id
                        )
                    )
                """)

                conn.execute("""
                    INSERT INTO run_attempts (
                        thread_id,
                        attempt_id,
                        runtime_seconds
                    )
                    VALUES (?, ?, ?)

                    ON CONFLICT(thread_id, attempt_id)
                    DO UPDATE SET
                        runtime_seconds = MAX(
                            run_attempts.runtime_seconds,
                            excluded.runtime_seconds
                        )
                """, (
                    str(thread_id),
                    str(attempt_id),
                    float(runtime_seconds)
                ))

    def runtime_summary(self, thread_id):

        with closing(sqlite3.connect(self.db_path)) as conn:

            with conn:

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS run_attempts (
                        thread_id TEXT NOT NULL,
                        attempt_id TEXT NOT NULL,
                        runtime_seconds REAL NOT NULL,

                        PRIMARY KEY (
                            thread_id,
                            attempt_id
                        )
                    )
                """)

            row = conn.execute("""
                SELECT
                    COUNT(*),
                    COALESCE(SUM(runtime_seconds), 0)

                FROM run_attempts
                WHERE thread_id = ?
            """, (str(thread_id),)).fetchone()

        return {
            "execution_attempts": row[0],
            "cumulative_runtime_seconds": round(
                row[1], 2
            )
        }

