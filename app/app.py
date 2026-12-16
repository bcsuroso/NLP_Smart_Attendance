import argparse
import csv
import sqlite3
import sys
import threading
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gradio as gr
import pandas as pd

import core
from mock_data import STUDENTS, COURSES, LECTURERS, SEMESTER_START, build_database

APP_DIR = core.APP_DIR
DB_PATH = APP_DIR / "mock_attendance.db"
LOG_PATH = APP_DIR / "test_log.csv"
CHECKPOINT = core.ROOT / "checkpoints" / "model3_lite_char_multi.pt"
CONFIDENCE_THRESHOLD = 0.60   # below this, the app warns and offers other interpretations
ROLES = ["Admin"] + list(LECTURERS)
WEEKDAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat"]
# Column and status names shown to users (Indonesian)
DISPLAY_COLUMNS = {"date": "tanggal", "course": "kelas", "student": "mahasiswa", "status": "status",
                   "arrival_time": "jam_datang", "n_records": "jumlah_catatan", "n_students": "jumlah_mahasiswa",
                   "percent": "persen"}
DISPLAY_STATUS = {"present": "hadir", "late": "telat", "absent": "alpa"}
_log_lock = threading.Lock()
MODEL = None


def db_today():
    with sqlite3.connect(DB_PATH) as con:
        return date.fromisoformat(con.execute("SELECT value FROM meta WHERE key='today'").fetchone()[0])


def prepare_db(force=False):
    # bikin db kalau gaada
    if force or not DB_PATH.exists() or db_today() != date.today():
        build_database(DB_PATH, date.today())
    return db_today()


def for_display(df):
    df = df.rename(columns=DISPLAY_COLUMNS)
    if "status" in df:
        df["status"] = df["status"].map(DISPLAY_STATUS).fillna(df["status"])
    return df


def label_text(label):
    o, s, g = label
    return "lainnya (di luar data presensi)" if o == "lainnya" else f"{o} · {s} · {g}"


def write_log(row):
    with _log_lock:
        new_file = not LOG_PATH.exists()
        with open(LOG_PATH, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new_file:
                writer.writeheader()
            writer.writerow(row)


# ---------------------------------------------------------------- UI 
def show(text, role, label, candidates, chosen_manually=False):
    r = core.answer(text, label, role, DB_PATH, db_today())
    p_top = candidates[0][1]
    p_label = dict(candidates).get(label, 0.0)
    info = [f"**Interpretasi:** {label_text(label)} (keyakinan {100 * p_label:.0f}%)"]
    slots = r["slots"]
    if slots:
        parts = [f"waktu: {slots['period']} ({slots['start']:%d-%m-%Y} s.d. {slots['end']:%d-%m-%Y})"]
        if "course" in slots:
            parts.append(f"kelas: {slots['course']}")
        elif role != "Admin":
            parts.append(f"kelas: semua kelas {role} ({', '.join(LECTURERS[role])})")
        if "student" in slots:
            parts.append(f"nama: {slots['student']}")
        info.append("**Slot:** " + " · ".join(parts))
    if r["assumptions"]:
        info.append("**Asumsi:** " + "; ".join(r["assumptions"]))
    reply = r["answer"]
    if p_top < CONFIDENCE_THRESHOLD and not chosen_manually:
        reply = ("⚠️ *Saya kurang yakin dengan maksud pertanyaan ini. Kalau jawabannya tidak sesuai, "
                 "pilih interpretasi lain di bawah.*\n\n" + reply)
    radio = gr.update(choices=[label_text(k) for k, _ in candidates], value=label_text(label), visible=True)
    state = {"text": text, "role": role, "label": "|".join(label), "confidence": round(p_label, 3),
             "candidates": candidates, "manual": chosen_manually}
    return (reply, "\n\n".join(info), for_display(r["result"]), r["sql"] or "-- tidak ada query", radio, state,
            "Apakah jawabannya sesuai maksudmu? Klik **Benar** atau **Salah**.")


def ask(text, role):
    text = (text or "").strip()
    if not text:
        return ("Tulis pertanyaan dulu.", "", pd.DataFrame(), "", gr.update(visible=False), None, "")
    candidates = MODEL.interpret(text, top=3)
    return show(text, role, candidates[0][0], candidates)


def use_alternative(choice, state):
    if not state:
        return (gr.update(),) * 7
    label = next(k for k, _ in state["candidates"] if label_text(k) == choice)
    return show(state["text"], state["role"], label, state["candidates"], chosen_manually=True)


def rate(rating, note, state):
    if not state:
        return "Belum ada jawaban untuk dinilai."
    c = state["candidates"]
    write_log({"timestamp": datetime.now().isoformat(timespec="seconds"), "role": state["role"],
               "question": state["text"], "label_used": state["label"], "confidence": state["confidence"],
               "chosen_manually": state["manual"], "prediction_1": "|".join(c[0][0]), "p_1": round(c[0][1], 3),
               "prediction_2": "|".join(c[1][0]) if len(c) > 1 else "", "p_2": round(c[1][1], 3) if len(c) > 1 else "",
               "rating": rating, "note": (note or "").strip()})
    return f"Terima kasih, penilaian **{rating}** tercatat."


def data_overview():
    today = db_today()
    courses = pd.DataFrame([{"kelas": c, "dosen": lec, "hari": ", ".join(WEEKDAY_NAMES[d] for d in days), "jam": start}
                            for c, (lec, days, start) in COURSES.items()])
    latest = core.run_query(DB_PATH, "SELECT * FROM attendance ORDER BY date DESC, course, student LIMIT 15", {})
    n = core.run_query(DB_PATH, "SELECT COUNT(*) AS n FROM attendance", {}).iloc[0]["n"]
    text = (f"**Hari ini (menurut database):** {today:%d-%m-%Y} · **Jumlah catatan:** {n} · "
            f"**Semester mulai:** {SEMESTER_START:%d-%m-%Y}\n\n**Mahasiswa ({len(STUDENTS)}):** {', '.join(STUDENTS)}\n\n"
            "Status: `hadir`, `telat` (tetap dihitung hadir), `alpa` (tidak hadir).")
    return text, courses, for_display(latest)


def rebuild():
    prepare_db(force=True)
    return data_overview()


# ---------------------------------------------------------------- layout 
EXAMPLES = [
    ["siapa aja yg bolos kemarin", "Admin"],
    ["brp org yg telat di kelas NLP minggu lalu", "Dr. Wulan"],
    ["andi tadi masuk ga?", "Admin"],
    ["persentase kehadiran tiap kelas semester ini", "Admin"],
    ["siapa yang paling sering telat", "Pak Hendra"],
    ["kelasku kok sepi ya", "Bu Ratna"],
    ["berapa jumlah mahasiswa yang terlambat setiap hari minggu ini", "Admin"],
    ["presentase kehadran budi", "Admin"],
    ["yg bolos 2 minggu lalu siapa aja", "Admin"],
    ["tampilkan nilai UTS kelas CV", "Admin"],
    ["yg telat di kelas Kalkulus minggu ini siapa", "Dr. Wulan"],
]

GUIDE = "\n".join([
    '### Cara menguji',
    '1. Pilih **peran**: Admin melihat semua kelas; dosen hanya melihat kelas yang ia ajar.',
    '2. Tulis pertanyaan tentang presensi **dengan gaya bahasamu sendiri** (boleh singkatan, typo, bahasa santai).',
    '3. Baca jawabannya, lalu klik **Benar** kalau sesuai maksudmu atau **Salah** kalau tidak. Kalau salah, tulis singkat maksudmu di kolom catatan.',
    '4. Kalau aplikasi bilang kurang yakin, coba pilih interpretasi lain lalu nilai lagi.',
    '',
    'Penilaianmu disimpan untuk mengukur seberapa sering model benar pada pertanyaan dari orang yang belum pernah dilihat model.',
    '',
    '### Yang bisa ditanyakan',
    '- **Menampilkan**: siapa yang hadir / tidak hadir / telat',
    '- **Menghitung**: berapa yang hadir / bolos / telat',
    '- **Persentase**: tingkat kehadiran / ketidakhadiran / keterlambatan',
    '- **Mengecek**: apakah seseorang hadir / telat / bolos',
    '- dikelompokkan **per mahasiswa, per kelas, atau per hari**, untuk hari ini, kemarin, minggu ini/lalu, 2 minggu lalu, bulan ini/lalu, semester, atau tanggal tertentu',
    '',
    '### Catatan',
    '- Semua nama, kelas, dan dosen **fiktif**; daftarnya ada di tab *Data bayangan*.',
    '- Yang dicatat hanya pertanyaan, prediksi model, dan penilaianmu. **Jangan menulis data pribadi asli.**',
])


def build_ui():
    with gr.Blocks(title="Tanya Presensi") as demo:
        gr.Markdown("# Tanya Presensi dengan Bahasa Natural\n"
                    "UAS NLP Kelompok D · Model 3 (IndoBERT-lite + Char-CNN, 3 kepala) · data bayangan")
        state = gr.State(None)
        with gr.Tab("Tanya"):
            with gr.Row():
                role = gr.Dropdown(ROLES, value="Admin", label="Masuk sebagai", scale=1)
                question = gr.Textbox(label="Pertanyaan", placeholder="contoh: brp org yg telat di NLP minggu lalu", scale=4)
            ask_button = gr.Button("Tanya", variant="primary")
            reply = gr.Markdown()
            with gr.Accordion("Bagaimana model memahami pertanyaan ini", open=False):
                info = gr.Markdown()
                sql = gr.Code(label="SQL yang dijalankan (read-only)", language="sql")
            alternatives = gr.Radio(label="Interpretasi lain (urut dari paling mungkin)", visible=False)
            alt_button = gr.Button("Pakai interpretasi ini")
            result = gr.Dataframe(label="Hasil", interactive=False, wrap=True)
            gr.Markdown("**Penilaian:** apakah jawaban di atas sesuai dengan maksud pertanyaanmu?")
            with gr.Row():
                correct_button = gr.Button("✅ Benar")
                wrong_button = gr.Button("❌ Salah")
            note = gr.Textbox(label="Catatan (opsional): kalau salah, apa maksudmu?", lines=1)
            rating_status = gr.Markdown()
            gr.Examples(EXAMPLES, inputs=[question, role], label="Contoh pertanyaan")

            outputs = [reply, info, result, sql, alternatives, state, rating_status]
            ask_button.click(ask, [question, role], outputs)
            question.submit(ask, [question, role], outputs)
            alt_button.click(use_alternative, [alternatives, state], outputs)
            correct_button.click(lambda n, s: rate("benar", n, s), [note, state], rating_status)
            wrong_button.click(lambda n, s: rate("salah", n, s), [note, state], rating_status)
        with gr.Tab("Data bayangan"):
            overview = gr.Markdown()
            course_table = gr.Dataframe(label="Kelas dan dosen", interactive=False)
            latest_table = gr.Dataframe(label="15 catatan terbaru", interactive=False)
            gr.Button("Buat ulang database (tanggal hari ini)").click(rebuild, None, [overview, course_table, latest_table])
            demo.load(data_overview, None, [overview, course_table, latest_table])
        with gr.Tab("Panduan uji"):
            gr.Markdown(GUIDE)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true", help="no public link")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--password", default=None, help="enable login (username: penguji)")
    args = parser.parse_args()
    if not CHECKPOINT.exists():
        sys.exit(f"Checkpoint not found: {CHECKPOINT}\nRun notebook/UAS_NLP_v2.ipynb first.")
    print("Today (database):", prepare_db())
    print("Loading Model 3 ...")
    MODEL = core.Interpreter(CHECKPOINT)
    demo = build_ui()
    demo.queue().launch(share=not args.local, server_port=args.port,
                        auth=("penguji", args.password) if args.password else None)
