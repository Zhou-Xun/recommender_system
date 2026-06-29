"""Build SQLite demo database from processed CSV or MovieLens 1M raw files."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw" / "ml-1m"
DB_PATH = PROCESSED / "demo.db"


def _import_movielens_1m(conn: sqlite3.Connection) -> bool:
    ratings_path = RAW / "ratings.dat"
    users_path = RAW / "users.dat"
    movies_path = RAW / "movies.dat"
    if not all(p.exists() for p in (ratings_path, users_path, movies_path)):
        return False

    conn.executescript(
        """
        DROP TABLE IF EXISTS ratings;
        DROP TABLE IF EXISTS users;
        DROP TABLE IF EXISTS movies;
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY,
            gender TEXT,
            age INTEGER,
            occupation INTEGER,
            zip TEXT
        );
        CREATE TABLE movies (
            item_id INTEGER PRIMARY KEY,
            title TEXT,
            genres TEXT
        );
        CREATE TABLE ratings (
            user_id INTEGER,
            item_id INTEGER,
            rating REAL,
            timestamp INTEGER,
            PRIMARY KEY (user_id, item_id)
        );
        """
    )
    with users_path.open(encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            conn.execute(
                "INSERT INTO users VALUES (?,?,?,?,?)",
                (int(parts[0]), parts[1], int(parts[2]), int(parts[3]), parts[4]),
            )
    with movies_path.open(encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            conn.execute(
                "INSERT INTO movies VALUES (?,?,?)",
                (int(parts[0]), parts[1], parts[2] if len(parts) > 2 else ""),
            )
    with ratings_path.open(encoding="latin-1") as f:
        batch = []
        for line in f:
            parts = line.strip().split("::")
            batch.append((int(parts[0]), int(parts[1]), float(parts[2]), int(parts[3])))
            if len(batch) >= 5000:
                conn.executemany("INSERT INTO ratings VALUES (?,?,?,?)", batch)
                batch.clear()
        if batch:
            conn.executemany("INSERT INTO ratings VALUES (?,?,?,?)", batch)
    conn.commit()
    return True


def _import_csv(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        DROP TABLE IF EXISTS ratings;
        DROP TABLE IF EXISTS users;
        DROP TABLE IF EXISTS movies;
        CREATE TABLE users (
            user_id INTEGER PRIMARY KEY,
            gender TEXT,
            age INTEGER,
            occupation INTEGER,
            zip TEXT
        );
        CREATE TABLE movies (
            item_id INTEGER PRIMARY KEY,
            title TEXT,
            genres TEXT
        );
        CREATE TABLE ratings (
            user_id INTEGER,
            item_id INTEGER,
            rating REAL,
            timestamp INTEGER,
            PRIMARY KEY (user_id, item_id)
        );
        """
    )
    with (PROCESSED / "users.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            conn.execute(
                "INSERT INTO users VALUES (?,?,?,?,?)",
                (int(row["user_id"]), row["gender"], int(row["age"]), int(row["occupation"]), row["zip"]),
            )
    with (PROCESSED / "movies.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            conn.execute(
                "INSERT INTO movies VALUES (?,?,?)",
                (int(row["item_id"]), row["title"], row["genres"]),
            )
    with (PROCESSED / "ratings.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            conn.execute(
                "INSERT INTO ratings VALUES (?,?,?,?)",
                (int(row["user_id"]), int(row["item_id"]), float(row["rating"]), int(row["timestamp"])),
            )
    conn.commit()


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    if not (PROCESSED / "ratings.csv").exists():
        import runpy
        runpy.run_path(str(ROOT / "ml" / "scripts" / "prepare_demo_data.py"), run_name="__main__")
    conn = sqlite3.connect(DB_PATH)
    if _import_movielens_1m(conn):
        print(f"Imported MovieLens 1M from {RAW} -> {DB_PATH}")
    else:
        _import_csv(conn)
        print(f"Imported demo CSV -> {DB_PATH}")
    conn.close()


if __name__ == "__main__":
    main()
