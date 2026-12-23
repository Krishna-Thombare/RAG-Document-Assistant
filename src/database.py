import json
from contextlib import contextmanager

import mysql.connector
import streamlit as st

@contextmanager
def get_cursor():
    """Open a connection, commit on success and always close it."""
    # Settings come from the .streamlit/secrets.toml
    conn = mysql.connector.connect(**st.secrets["mysql"])
    cursor = conn.cursor(dictionary=True)
    try:
        yield cursor
        conn.commit()
    finally:
        cursor.close()
        conn.close()

def save_user(google_id: str, email: str, name: str) -> int:
    """Add the user on first login, or update their details. Returns the user's id."""
    with get_cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO users (google_id, email, name)
            VALUES (%s, %s, %s)
            ON DUPLICATE KEY UPDATE id = LAST_INSERT_ID(id), email = %s, name = %s
            """,
            (google_id, email, name, email, name),
        )
        return cursor.lastrowid

# Every function below takes user_id, so users can only reach their own chats
def list_conversations(user_id: int) -> list:
    with get_cursor() as cursor:
        cursor.execute(
            "SELECT id, title FROM conversations WHERE user_id = %s ORDER BY updated_at DESC, id DESC",
            (user_id,),
        )
        return cursor.fetchall()

def load_conversation(conversation_id: int, user_id: int):
    """Return (document names, messages), or None if the chat is not this user's."""
    with get_cursor() as cursor:
        cursor.execute(
            "SELECT documents FROM conversations WHERE id = %s AND user_id = %s",
            (conversation_id, user_id),
        )
        conversation = cursor.fetchone()
        if not conversation:
            return None

        cursor.execute(
            "SELECT role, message, sources FROM messages WHERE conversation_id = %s ORDER BY id",
            (conversation_id,),
        )
        messages = [
            {
                "role": row["role"],
                "content": row["message"],
                "sources": json.loads(row["sources"]) if row["sources"] else [],
            }
            for row in cursor.fetchall()
        ]
        return json.loads(conversation["documents"] or "[]"), messages

def load_chunks(conversation_id: int, user_id: int) -> list:
    with get_cursor() as cursor:
        cursor.execute(
            """
            SELECT c.text, c.source, c.page FROM chunks c
            JOIN conversations v ON v.id = c.conversation_id
            WHERE v.id = %s AND v.user_id = %s
            ORDER BY c.id
            """,
            (conversation_id, user_id),
        )
        return cursor.fetchall()

def save_exchange(user_id, conversation_id, question, answer, sources, documents, chunks) -> int:
    """Save a question and answer. A new chat is created if conversation_id is None."""
    with get_cursor() as cursor:
        if conversation_id is None:
            cursor.execute(
                "INSERT INTO conversations (user_id, title, documents) VALUES (%s, %s, %s)",
                (user_id, question[:60], json.dumps(documents)),
            )
            conversation_id = cursor.lastrowid
            if chunks:
                cursor.executemany(
                    "INSERT INTO chunks (conversation_id, text, source, page) VALUES (%s, %s, %s, %s)",
                    [(conversation_id, c["text"], c["source"], c["page"]) for c in chunks],
                )
        else:
            cursor.execute(
                "SELECT id FROM conversations WHERE id = %s AND user_id = %s",
                (conversation_id, user_id),
            )
            if not cursor.fetchone():
                raise PermissionError("This chat does not belong to the user.")
            cursor.execute(
                "UPDATE conversations SET updated_at = CURRENT_TIMESTAMP WHERE id = %s",
                (conversation_id,),
            )

        cursor.executemany(
            "INSERT INTO messages (conversation_id, role, message, sources) VALUES (%s, %s, %s, %s)",
            [
                (conversation_id, "user", question, None),
                (conversation_id, "assistant", answer, json.dumps(sources)),
            ],
        )
        return conversation_id

def rename_conversation(conversation_id: int, user_id: int, title: str):
    with get_cursor() as cursor:
        # updated_at = updated_at keeps the chat's place in the list
        cursor.execute(
            "UPDATE conversations SET title = %s, updated_at = updated_at WHERE id = %s AND user_id = %s",
            (title, conversation_id, user_id),
        )

def delete_conversation(conversation_id: int, user_id: int):
    """Messages and chunks are removed with the chat (ON DELETE CASCADE)."""
    with get_cursor() as cursor:
        cursor.execute(
            "DELETE FROM conversations WHERE id = %s AND user_id = %s",
            (conversation_id, user_id),
        )

def questions_today(user_id: int) -> int:
    with get_cursor() as cursor:
        cursor.execute(
            "SELECT questions FROM daily_usage WHERE user_id = %s AND day = UTC_DATE()",
            (user_id,),
        )
        row = cursor.fetchone()
        return row["questions"] if row else 0

def count_question(user_id: int):
    with get_cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO daily_usage (user_id, day, questions) VALUES (%s, UTC_DATE(), 1)
            ON DUPLICATE KEY UPDATE questions = questions + 1
            """,
            (user_id,),
        )