"""Fast doc_id → text lookup backed by SQLite on /vscratch."""

import sqlite3


class DocStore:
    """Fast doc_id → text lookup from SQLite on /vscratch."""

    def __init__(self, db_path: str):
        self.db_path = db_path

    def _connect(self):
        """Short-lived read connection; safer with concurrent requests."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA query_only=ON")
        conn.execute("PRAGMA mmap_size=1073741824")  # 1GB mmap
        return conn

    def get_texts(self, doc_ids: list[str]) -> tuple[list[str], list[str], list[str]]:
        """Returns (texts, found_ids, missing_ids).

        texts and found_ids are parallel lists of docs that were found.
        missing_ids lists any doc_ids not in the docstore.
        """
        if not doc_ids:
            return [], [], []

        # SQLite parameter limit is often 999; chunk to stay safe.
        max_params = 500
        id_to_text: dict[str, str] = {}
        conn = self._connect()
        try:
            for i in range(0, len(doc_ids), max_params):
                chunk = doc_ids[i : i + max_params]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"SELECT doc_id, text FROM documents WHERE doc_id IN ({placeholders})",
                    chunk,
                ).fetchall()
                id_to_text.update({r[0]: r[1] for r in rows})
        finally:
            conn.close()

        texts, found_ids, missing_ids = [], [], []
        for did in doc_ids:
            if did in id_to_text:
                texts.append(id_to_text[did])
                found_ids.append(did)
            else:
                missing_ids.append(did)

        return texts, found_ids, missing_ids

    @staticmethod
    def build_from_tsv(tsv_path: str, db_path: str):
        """One-time build: collection.tsv → docstore.sqlite"""
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, text TEXT)")
        batch = []
        with open(tsv_path) as f:
            for line in f:
                doc_id, text = line.strip().split("\t", 1)
                batch.append((doc_id, text))
                if len(batch) >= 50000:
                    conn.executemany("INSERT INTO documents VALUES (?,?)", batch)
                    conn.commit()
                    batch = []
        if batch:
            conn.executemany("INSERT INTO documents VALUES (?,?)", batch)
            conn.commit()
        conn.execute("PRAGMA optimize")
        conn.close()
