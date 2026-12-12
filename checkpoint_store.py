
import hashlib
import json
import sqlite3

from pathlib import Path


class PaperCheckpointStore:

    def __init__(self, db_path):

        self.db_path = str(db_path)

        Path(self.db_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with sqlite3.connect(self.db_path) as conn:

            conn.execute("""
                CREATE TABLE IF NOT EXISTS paper_checkpoints (
                    cache_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
            """)

    @staticmethod
    def make_key(
        paper,
        profile,
        model_id,
        version="evidence-v3"
    ):

        content = {
            "pmid": paper["pmid"],
            "title": paper.get("title", ""),
            "abstract": paper.get("abstract", ""),
            "publication_types": paper.get(
                "publication_types", []
            ),
            "profile": profile,
            "model_id": model_id,
            "version": version
        }

        serialized = json.dumps(
            content,
            sort_keys=True,
            ensure_ascii=False
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def load(self, key):

        with sqlite3.connect(self.db_path) as conn:

            row = conn.execute(
                """
                SELECT payload
                FROM paper_checkpoints
                WHERE cache_key = ?
                """,
                (key,)
            ).fetchone()

        if row is None:
            return None

        return json.loads(row[0])

    def save(self, key, payload):

        with sqlite3.connect(self.db_path) as conn:

            conn.execute(
                """
                INSERT OR REPLACE
                INTO paper_checkpoints (
                    cache_key,
                    payload
                )
                VALUES (?, ?)
                """,
                (
                    key,
                    json.dumps(
                        payload,
                        ensure_ascii=False
                    )
                )
            )
