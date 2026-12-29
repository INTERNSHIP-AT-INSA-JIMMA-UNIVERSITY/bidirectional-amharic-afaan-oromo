
from __future__ import annotations

import sqlite3
from pathlib import Path


# ============================================================
# PROJECT DATABASE CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATABASE_PATH = PROJECT_ROOT / "database" / "translation_system.db"


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database() -> None:

    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)

    try:
        connection.execute("PRAGMA foreign_keys = ON")

        cursor = connection.cursor()

        # ----------------------------------------------------
        # 1. TRANSLATION HISTORY TABLE
        # ----------------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS translations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_text TEXT NOT NULL,
                translated_text TEXT NOT NULL,
                direction TEXT NOT NULL
                    CHECK (direction IN ('am_to_om', 'om_to_am')),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # ----------------------------------------------------
        # 2. USER FEEDBACK TABLE
        # ----------------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                translation_id INTEGER NOT NULL,
                feedback_type TEXT NOT NULL
                    CHECK (
                        feedback_type IN (
                            'correct',
                            'incorrect',
                            'partially_correct'
                        )
                    ),
                comment TEXT,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                FOREIGN KEY (translation_id)
                    REFERENCES translations(id)
                    ON DELETE CASCADE
            )
        """)

        # ----------------------------------------------------
        # 3. BILINGUAL GLOSSARY TABLE
        # ----------------------------------------------------

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS glossary (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amharic_term TEXT NOT NULL,
                oromo_term TEXT NOT NULL,
                domain TEXT,
                review_status TEXT NOT NULL DEFAULT 'pending'
                    CHECK (
                        review_status IN (
                            'pending',
                            'reviewed',
                            'rejected'
                        )
                    ),
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                UNIQUE (amharic_term, oromo_term)
            )
        """)

        # ----------------------------------------------------
        # 4. DATABASE INDEXES
        # ----------------------------------------------------

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_translations_direction
            ON translations(direction)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_translations_created_at
            ON translations(created_at)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_feedback_translation_id
            ON feedback(translation_id)
        """)

        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_glossary_domain
            ON glossary(domain)
        """)

        connection.commit()

        print("DATABASE INITIALIZED SUCCESSFULLY")
        print("----------------------------------")
        print(f"Database: {DATABASE_PATH}")

        for table in ("translations", "feedback", "glossary"):
            print(f"Table created or verified: {table}")

    except Exception:
        connection.rollback()
        raise

    finally:
        connection.close()


if __name__ == "__main__":
    initialize_database()
