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
