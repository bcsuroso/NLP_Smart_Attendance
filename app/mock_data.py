# Mock attendance database (all students, courses, and lecturers are fictional).
import random
import sqlite3
from datetime import date, timedelta
from pathlib import Path

STUDENTS = ["Andi", "Budi", "Citra", "Dewi", "Eko", "Fajar", "Gita", "Hana", "Rio", "Kevin",
            "Lina", "Maya", "Nando", "Olivia", "Putra", "Rina", "Sari", "Tono", "Umar", "Vina"]


COURSES = {
    "NLP":        ("Dr. Wulan", [0, 3], "08:00"),
    "CV":         ("Dr. Wulan", [1, 4], "10:00"),
    "Kalkulus":   ("Pak Hendra", [0, 2], "13:00"),
    "Statistika": ("Pak Hendra", [1, 3], "08:00"),
    "Basis Data": ("Bu Ratna", [2, 4], "08:00"),
    "EA":         ("Bu Ratna", [0, 3], "13:00"),
}
LECTURERS = {}
for course, (lecturer, _, _) in COURSES.items():
    LECTURERS.setdefault(lecturer, []).append(course)

SEMESTER_START = date(2026, 8, 17)


def build_database(path: Path, today: date, seed: int = 42) -> None:

    rng = random.Random(seed)

    habits = {s: (rng.uniform(0.02, 0.18), rng.uniform(0.03, 0.20)) for s in STUDENTS}

    enrolled = {c: sorted(rng.sample(STUDENTS, rng.randint(12, 16))) for c in COURSES}
    rows = []
    day = SEMESTER_START
    while day <= today:
        for course, (_, weekdays, start) in COURSES.items():
            if day.weekday() not in weekdays:
                continue
            hour, minute = map(int, start.split(":"))
            for student in enrolled[course]:
                p_absent, p_late = habits[student]
                x = rng.random()
                if x < p_absent:
                    rows.append((student, course, day.isoformat(), "absent", None))
                elif x < p_absent + p_late:
                    m = minute + rng.randint(16, 45)
                    rows.append((student, course, day.isoformat(), "late", f"{hour + m // 60:02d}:{m % 60:02d}"))
                else:
                    m = minute - rng.randint(0, 15)
                    h = hour - (1 if m < 0 else 0)
                    rows.append((student, course, day.isoformat(), "present", f"{h:02d}:{m % 60:02d}"))
        day += timedelta(days=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE attendance(student TEXT, course TEXT, date TEXT, status TEXT, arrival_time TEXT)")
        con.executemany("INSERT INTO attendance VALUES (?,?,?,?,?)", rows)
        con.execute("CREATE TABLE meta(key TEXT, value TEXT)")
        con.execute("INSERT INTO meta VALUES ('today', ?)", (today.isoformat(),))
