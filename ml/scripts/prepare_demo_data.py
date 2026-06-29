"""Generate MovieLens-style demo CSV for local teaching."""

from __future__ import annotations

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "processed"

MOVIES = [
    (1, "Toy Story (1995)", "Animation|Children's|Comedy"),
    (2, "Jumanji (1995)", "Adventure|Children's|Fantasy"),
    (3, "Grumpier Old Men (1995)", "Comedy|Romance"),
    (4, "Waiting to Exhale (1995)", "Comedy|Drama"),
    (5, "Father of the Bride Part II (1995)", "Comedy"),
    (6, "Heat (1995)", "Action|Crime|Thriller"),
    (7, "Sabrina (1995)", "Comedy|Romance"),
    (8, "Tom and Huck (1995)", "Adventure|Children's"),
    (9, "Suddenly, Last Summer (1959)", "Drama"),
    (10, "GoldenEye (1995)", "Action|Adventure|Thriller"),
    (11, "The American President (1995)", "Comedy|Drama|Romance"),
    (12, "Dracula: Dead and Loving It (1995)", "Comedy|Horror"),
    (13, "Balto (1995)", "Animation|Children's"),
    (14, "Nixon (1995)", "Drama"),
    (15, "Cutthroat Island (1995)", "Action|Adventure|Romance"),
    (16, "Casino (1995)", "Drama|Thriller"),
    (17, "Sense and Sensibility (1995)", "Drama|Romance"),
    (18, "Four Rooms (1995)", "Thriller"),
    (19, "Ace Ventura: When Nature Calls (1995)", "Comedy"),
    (20, "Money Train (1995)", "Action|Comedy|Drama"),
]

USERS = [
    (1, "M", 1, 10, "48067"),
    (2, "F", 56, 16, "70072"),
    (3, "M", 25, 15, "55117"),
    (4, "M", 45, 7, "02460"),
    (5, "M", 25, 20, "55455"),
    (6, "F", 50, 9, "55117"),
    (7, "M", 35, 1, "06810"),
    (8, "M", 25, 12, "11413"),
    (9, "M", 25, 4, "55117"),
    (10, "F", 35, 1, "95370"),
]

# Hand-crafted ratings with patterns for teaching
RATINGS = [
    (1, 1, 5, 978824291),
    (1, 6, 4, 978824292),
    (1, 10, 5, 978824293),
    (1, 13, 3, 978824294),
    (2, 2, 3, 978824295),
    (2, 3, 4, 978824296),
    (2, 7, 5, 978824297),
    (2, 11, 4, 978824298),
    (3, 1, 4, 978824299),
    (3, 6, 5, 978824300),
    (3, 10, 4, 978824301),
    (3, 16, 5, 978824302),
    (4, 4, 2, 978824303),
    (4, 5, 5, 978824304),
    (4, 11, 4, 978824305),
    (4, 19, 5, 978824306),
    (5, 8, 4, 978824307),
    (5, 13, 5, 978824308),
    (5, 1, 3, 978824309),
    (6, 3, 5, 978824310),
    (6, 7, 4, 978824311),
    (6, 17, 5, 978824312),
    (7, 6, 5, 978824313),
    (7, 10, 4, 978824314),
    (7, 15, 3, 978824315),
    (8, 2, 4, 978824316),
    (8, 12, 3, 978824317),
    (8, 19, 5, 978824318),
    (9, 1, 5, 978824319),
    (9, 10, 5, 978824320),
    (9, 20, 4, 978824321),
    (10, 4, 4, 978824322),
    (10, 11, 5, 978824323),
    (10, 17, 4, 978824324),
    # extra density
    (1, 2, 3, 978824325),
    (2, 1, 4, 978824326),
    (3, 2, 3, 978824327),
    (4, 1, 4, 978824328),
    (5, 6, 4, 978824329),
    (6, 1, 4, 978824330),
    (7, 1, 5, 978824331),
    (8, 6, 4, 978824332),
    (9, 6, 5, 978824333),
    (10, 6, 3, 978824334),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "movies.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "title", "genres"])
        w.writerows(MOVIES)
    with (OUT / "users.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "gender", "age", "occupation", "zip"])
        w.writerows(USERS)
    with (OUT / "ratings.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "item_id", "rating", "timestamp"])
        w.writerows(RATINGS)
    print(f"Demo data written to {OUT}")


if __name__ == "__main__":
    main()
