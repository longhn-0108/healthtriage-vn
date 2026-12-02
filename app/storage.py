import json
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import DATA_DIR

DB_PATH = DATA_DIR / "app_state.db"


def _get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Khởi tạo cơ sở dữ liệu SQLite cục bộ lưu hồ sơ người dùng và lịch sử trò chuyện."""
    with _get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                full_name TEXT DEFAULT '',
                age INTEGER,
                gender TEXT DEFAULT '',
                pregnancy_status TEXT DEFAULT '',
                underlying_conditions TEXT DEFAULT '',
                skipped_profile INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_logs (
                log_id TEXT PRIMARY KEY,
                user_id TEXT,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                route TEXT DEFAULT 'NORMAL_RAG',
                citations_json TEXT DEFAULT '[]',
                latency_ms REAL DEFAULT 0,
                feedback TEXT DEFAULT '',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id)
            )
            """
        )
        conn.commit()


def upsert_user_profile(
    user_id: Optional[str] = None,
    full_name: str = "",
    age: Optional[int] = None,
    gender: str = "",
    pregnancy_status: str = "",
    underlying_conditions: str = "",
    skipped_profile: bool = False,
) -> Dict[str, Any]:
    now = datetime.now().isoformat(timespec="seconds")
    uid = (user_id or "").strip() or f"USR-{uuid.uuid4().hex[:8].upper()}"
    with _get_conn() as conn:
        existing = conn.execute("SELECT user_id FROM users WHERE user_id = ?", (uid,)).fetchone()
        if existing:
            conn.execute(
                """
                UPDATE users
                SET full_name = ?, age = ?, gender = ?, pregnancy_status = ?,
                    underlying_conditions = ?, skipped_profile = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (
                    full_name.strip(),
                    age,
                    gender.strip(),
                    pregnancy_status.strip(),
                    underlying_conditions.strip(),
                    1 if skipped_profile else 0,
                    now,
                    uid,
                ),
            )
        else:
            conn.execute(
                """
                INSERT INTO users (
                    user_id, full_name, age, gender, pregnancy_status,
                    underlying_conditions, skipped_profile, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    full_name.strip(),
                    age,
                    gender.strip(),
                    pregnancy_status.strip(),
                    underlying_conditions.strip(),
                    1 if skipped_profile else 0,
                    now,
                    now,
                ),
            )
        conn.commit()
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (uid,)).fetchone()
        return dict(row)


def get_user(user_id: str) -> Optional[Dict[str, Any]]:
    if not user_id:
        return None
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM users WHERE user_id = ?", (user_id,)).fetchone()
        return dict(row) if row else None


def log_chat_turn(
    user_id: Optional[str],
    query: str,
    answer: str,
    route: str = "NORMAL_RAG",
    citations: Optional[List[Dict[str, Any]]] = None,
    latency_ms: float = 0.0,
) -> str:
    log_id = f"LOG-{uuid.uuid4().hex[:10].upper()}"
    now = datetime.now().isoformat(timespec="seconds")
    uid = (user_id or "").strip() or "GUEST"
    cit_compact = [
        {
            "doc_id": c.get("doc_id", ""),
            "document_title_vi": c.get("document_title_vi", ""),
            "page_range": c.get("page_range", ""),
            "specialty": c.get("specialty", ""),
        }
        for c in (citations or [])
    ]
    with _get_conn() as conn:
        if uid == "GUEST":
            conn.execute(
                """
                INSERT OR IGNORE INTO users (
                    user_id, full_name, age, gender, pregnancy_status,
                    underlying_conditions, skipped_profile, created_at, updated_at
                ) VALUES ('GUEST', 'Khách vãng lai', NULL, '', '', '', 1, ?, ?)
                """,
                (now, now),
            )
        conn.execute(
            """
            INSERT INTO chat_logs (
                log_id, user_id, query, answer, route, citations_json, latency_ms, feedback, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?)
            """,
            (
                log_id,
                uid,
                query,
                answer,
                route,
                json.dumps(cit_compact, ensure_ascii=False),
                round(float(latency_ms), 1),
                now,
            ),
        )
        conn.commit()
    return log_id


def update_chat_feedback(log_id: str, feedback: str) -> bool:
    if feedback not in ("up", "down", ""):
        return False
    with _get_conn() as conn:
        cur = conn.execute("UPDATE chat_logs SET feedback = ? WHERE log_id = ?", (feedback, log_id))
        conn.commit()
        return cur.rowcount > 0


def list_users_with_stats(q: str = "", limit: int = 100) -> List[Dict[str, Any]]:
    q_like = f"%{q.strip()}%"
    with _get_conn() as conn:
        rows = conn.execute(
            """
            SELECT u.*,
                   COUNT(c.log_id) AS chat_count,
                   MAX(c.created_at) AS last_chat_at
            FROM users u
            LEFT JOIN chat_logs c ON u.user_id = c.user_id
            WHERE (? = '%%' OR u.full_name LIKE ? OR u.user_id LIKE ? OR u.underlying_conditions LIKE ?)
            GROUP BY u.user_id
            ORDER BY COALESCE(MAX(c.created_at), u.updated_at) DESC
            LIMIT ?
            """,
            (q_like, q_like, q_like, q_like, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def list_chat_logs(
    q: str = "",
    route: str = "ALL",
    feedback: str = "ALL",
    user_id: str = "",
    limit: int = 100,
) -> List[Dict[str, Any]]:
    clauses = ["1=1"]
    params: List[Any] = []
    if q.strip():
        clauses.append("(c.query LIKE ? OR c.answer LIKE ? OR u.full_name LIKE ?)")
        like = f"%{q.strip()}%"
        params.extend([like, like, like])
    if route and route != "ALL":
        clauses.append("c.route = ?")
        params.append(route)
    if feedback and feedback != "ALL":
        clauses.append("c.feedback = ?")
        params.append(feedback)
    if user_id.strip():
        clauses.append("c.user_id = ?")
        params.append(user_id.strip())

    params.append(limit)
    sql = f"""
        SELECT c.*, u.full_name, u.age, u.gender, u.pregnancy_status, u.underlying_conditions
        FROM chat_logs c
        LEFT JOIN users u ON c.user_id = u.user_id
        WHERE {' AND '.join(clauses)}
        ORDER BY c.created_at DESC
        LIMIT ?
    """
    with _get_conn() as conn:
        rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            try:
                d["citations"] = json.loads(d.get("citations_json") or "[]")
            except Exception:
                d["citations"] = []
            out.append(d)
        return out


def get_overview_stats() -> Dict[str, Any]:
    with _get_conn() as conn:
        total_users = conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        total_chats = conn.execute("SELECT COUNT(*) FROM chat_logs").fetchone()[0]
        emergency_chats = conn.execute("SELECT COUNT(*) FROM chat_logs WHERE route = 'EMERGENCY_RED_FLAG_115'").fetchone()[0]
        up_count = conn.execute("SELECT COUNT(*) FROM chat_logs WHERE feedback = 'up'").fetchone()[0]
        down_count = conn.execute("SELECT COUNT(*) FROM chat_logs WHERE feedback = 'down'").fetchone()[0]
    return {
        "total_users": total_users,
        "total_chats": total_chats,
        "emergency_chats": emergency_chats,
        "feedback_up": up_count,
        "feedback_down": down_count,
    }
