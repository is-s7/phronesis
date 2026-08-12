"""SQLite persistence for routing decisions and latency."""
import sqlite3
from datetime import datetime

DB_PATH = "router_db.db"


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute(
        """
                CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            prompt TEXT,
            route_chosen INTEGER,
            model_used TEXT,
            latency_ms REAL,
            input_tokens INTEGER,
            output_tokens INTEGER,
            timestamp TEXT
        )
        """
    )
    conn.commit()
    return conn


def log_request(conn, prompt: str, route_chosen: int, model_used: str, latency_ms: float, input_tokens: int, output_tokens: int):
    conn.execute(
        "INSERT INTO logs (prompt, route_chosen, model_used, latency_ms, input_tokens, output_tokens, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (prompt, route_chosen, model_used, latency_ms, input_tokens, output_tokens, datetime.utcnow().isoformat()),
    )
    conn.commit()
