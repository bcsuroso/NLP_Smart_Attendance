import os
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json
import re
import sqlite3
from datetime import date, timedelta
from difflib import get_close_matches
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from mock_data import STUDENTS, LECTURERS, COURSES, SEMESTER_START

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
NA = "na"
LABELS = {
    "operasi": ["tampilkan", "hitung", "persentase", "cek", "lainnya"],
    "status": ["hadir", "tidak_hadir", "terlambat", "semua"],
    "pengelompokan": ["tidak_ada", "per_orang", "per_kelas", "per_hari"],
}
DIMENSIONS = list(LABELS)


def is_valid_combination(operation, status, grouping):
    if operation == "lainnya":
        return True
    if operation == "cek" and grouping != "tidak_ada":
        return False
    if operation == "persentase" and status == "semua":
        return False
    return True


VALID_COMBINATIONS = [("lainnya", NA, NA)] + [
    (o, s, g) for o in LABELS["operasi"] if o != "lainnya"
    for s in LABELS["status"] for g in LABELS["pengelompokan"] if is_valid_combination(o, s, g)]


# ---------------------------------------------------------------- model (arsitektur sama)
class CharCNN(nn.Module):
    def __init__(self, n_char, emb=32, filters=64, kernels=(2, 3, 4, 5)):
        super().__init__()
        self.emb = nn.Embedding(n_char, emb, padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(emb, filters, k) for k in kernels])
        self.dim = filters * len(kernels)

    def forward(self, ids):
        x = self.emb(ids).transpose(1, 2)
        return torch.cat([torch.relu(c(x)).max(-1).values for c in self.convs], -1)


class LiteMultiHead(nn.Module):
    def __init__(self, encoder, n_char, use_char=True, drop=0.1):
        super().__init__()
        self.enc = encoder
        self.char = CharCNN(n_char) if use_char else None
        dim = encoder.config.hidden_size + (self.char.dim if use_char else 0)
        self.drop = nn.Dropout(drop)
        self.heads = nn.ModuleDict({d: nn.Linear(dim, len(LABELS[d])) for d in DIMENSIONS})

    def forward(self, batch):
        h = self.enc(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state[:, 0]
        if self.char is not None:
            h = torch.cat([h, self.char(batch["char_ids"])], -1)
        return {d: head(self.drop(h)) for d, head in self.heads.items()}


def load_tokenizer(name):
    from transformers import BertTokenizerFast
    return BertTokenizerFast.from_pretrained(name)


def load_encoder(name):
    from transformers import AutoModel
    return AutoModel.from_pretrained(name)


class Interpreter:
    MAX_LEN, MAX_CHAR = 64, 160

    def __init__(self, checkpoint, model_name="indobenchmark/indobert-lite-base-p1"):
        chars = json.loads((APP_DIR / "char_vocab.json").read_text(encoding="utf-8"))
        self.char2id = {c: i + 2 for i, c in enumerate(chars)}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = load_tokenizer(model_name)
        self.model = LiteMultiHead(load_encoder(model_name), len(self.char2id) + 2, use_char=True)
        state = torch.load(checkpoint, map_location="cpu")
        n_ckpt = state["char.emb.weight"].shape[0]
        assert n_ckpt == len(self.char2id) + 2, f"Character vocabulary mismatch ({n_ckpt} vs {len(self.char2id) + 2})"
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def interpret(self, text, top=3):
        enc = self.tokenizer([text], truncation=True, max_length=self.MAX_LEN, padding="max_length", return_tensors="pt")
        ids = [self.char2id.get(c, 1) for c in text.lower()[:self.MAX_CHAR]]
        ids += [0] * (self.MAX_CHAR - len(ids))
        batch = {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "char_ids": torch.tensor([ids])}
        out = self.model({k: v.to(self.device) for k, v in batch.items()})
        logp = {d: torch.log_softmax(out[d][0], -1).cpu() for d in DIMENSIONS}
        scores = []
        for o, s, g in VALID_COMBINATIONS:
            v = logp["operasi"][LABELS["operasi"].index(o)]
            if o != "lainnya":
                v = v + logp["status"][LABELS["status"].index(s)] + logp["pengelompokan"][LABELS["pengelompokan"].index(g)]
            scores.append(v.item())
        prob = torch.softmax(torch.tensor(scores), 0)
        order = prob.argsort(descending=True)[:top].tolist()
        return [(VALID_COMBINATIONS[i], float(prob[i])) for i in order]


# ---------------------------------------------------------------- ekstraksi
COURSE_ALIASES = {
    "NLP": ["nlp", "natural language processing", "pemrosesan bahasa"],
    "CV": ["cv", "computer vision", "visi komputer", "komvis"],
    "Kalkulus": ["kalkulus", "kalk", "calculus"],
    "Statistika": ["statistika", "statistik", "stat", "statis"],
    "Basis Data": ["basis data", "basisdata", "basdat", "database"],
    "EA": ["ea", "enterprise architecture", "arsitektur enterprise"],
}
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "mei": 5, "jun": 6, "jul": 7, "agu": 8, "agt": 8, "aug": 8,
          "sep": 9, "okt": 10, "oct": 10, "nov": 11, "des": 12, "dec": 12}
WEEKDAYS = {"senin": 0, "selasa": 1, "rabu": 2, "kamis": 3, "jumat": 4, "jum'at": 4, "sabtu": 5, "minggu": 6}
NUMBER_WORDS = {"satu": 1, "se": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6, "tujuh": 7,
                "delapan": 8, "sembilan": 9, "sepuluh": 10}
_NUM = r"(\d{1,2}|satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan|sepuluh)"
_AGO = r"(lalu|llu|yang lalu|yg lalu|kemarin|kmrn|kemaren|sebelumnya)"
_UNITS = {"day": r"(hari|hr)", "week": r"(minggu|mgg|mg|ming|pekan)", "month": r"(bulan|bln)"}


def _monday(d):
    return d - timedelta(days=d.weekday())


def _to_int(token):
    return int(token) if token.isdigit() else NUMBER_WORDS[token]


def _month_start_back(today, n):
    y, m = today.year, today.month - n
    while m <= 0:
        m += 12
        y -= 1
    return date(y, m, 1)


def extract_numbered_period(low, today):
    # "2 minggu lalu", "tiga hari yg lalu", "2 bulan lalu": ngambil data
    for unit, pattern in _UNITS.items():
        m = re.search(rf"\b{_NUM}\s*{pattern}\s*{_AGO}\b", low)
        if m:
            n = _to_int(m.group(1))
            if unit == "day":
                d = today - timedelta(days=n)
                return d, d, f"{n} hari lalu ({d:%d-%m-%Y})"
            if unit == "week":
                start = _monday(today) - timedelta(days=7 * n)
                return start, start + timedelta(days=6), f"{n} minggu lalu"
            start = _month_start_back(today, n)
            return start, _month_start_back(today, n - 1) - timedelta(days=1), f"{n} bulan lalu"
    # "2 minggu terakhir", "7 hari terakhir": a range ending today
    for unit, pattern in _UNITS.items():
        m = re.search(rf"\b{_NUM}\s*{pattern}\s*(terakhir|belakangan|kebelakang|ke belakang)\b", low)
        if m:
            n = _to_int(m.group(1))
            if unit == "day":
                return today - timedelta(days=n - 1), today, f"{n} hari terakhir"
            if unit == "week":
                return today - timedelta(days=7 * n - 1), today, f"{n} minggu terakhir"
            return _month_start_back(today, n - 1), today, f"{n} bulan terakhir"
    return None


def extract_period(low, today):
    found = extract_numbered_period(low, today)
    if found:
        return found
    m = re.search(r"\b(\d{1,2})\s*(jan|feb|mar|apr|mei|jun|jul|agu|agt|aug|sep|okt|oct|nov|des|dec)\w*", low)
    if m:
        try:
            d = date(today.year, MONTHS[m.group(2)], int(m.group(1)))
            if d > today:
                d = d.replace(year=d.year - 1)
            return d, d, f"tanggal {d:%d-%m-%Y}"
        except ValueError:
            pass
    patterns = [
        (r"\b(minggu|mgg|mg|ming|pekan)\s*(lalu|llu|kemarin|kmrn|kemaren|kmren|sebelumnya)\b",
         lambda t: (_monday(t) - timedelta(days=7), _monday(t) - timedelta(days=1), "minggu lalu")),
        (r"\b(minggu|mgg|mg|ming|pekan)\s*ini\b", lambda t: (_monday(t), t, "minggu ini")),
        (r"\b(bulan|bln)\s*(lalu|llu|kemarin|kmrn)\b",
         lambda t: ((t.replace(day=1) - timedelta(days=1)).replace(day=1), t.replace(day=1) - timedelta(days=1), "bulan lalu")),
        (r"\b(bulan|bln)\s*ini\b", lambda t: (t.replace(day=1), t, "bulan ini")),
        (r"\b(semester|smt|smester|sem)\b", lambda t: (SEMESTER_START, t, "semester ini")),
        (r"\b(kemarin|kmrn|kemaren|kmren|kmarin)\b", lambda t: (t - timedelta(days=1), t - timedelta(days=1), "kemarin")),
        (r"\b(hari ini|hr ini|tadi|td|tdi|pagi ini|barusan|sekarang|skrg)\b", lambda t: (t, t, "hari ini")),
    ]
    for pattern, period in patterns:
        if re.search(pattern, low):
            return period(today)
    for name, weekday in WEEKDAYS.items():
        if name != "minggu" and re.search(rf"\b{name}\b", low):
            d = today - timedelta(days=(today.weekday() - weekday) % 7)
            return d, d, f"hari {name.capitalize()} ({d:%d-%m-%Y})"
    return None


def extract_slots(text, label, today):
    low = text.lower()
    slots, assumptions = {}, []
    words = re.findall(r"[a-z]+", low)
    students_low = {s.lower(): s for s in STUDENTS}
    for w in words:
        if w in students_low:
            slots["student"] = students_low[w]
            break
    else:
        for w in words:
            if len(w) >= 4:
                match = get_close_matches(w, list(students_low), n=1, cutoff=0.8)
                if match:
                    slots["student"] = students_low[match[0]]
                    assumptions.append(f'"{w}" dibaca sebagai {slots["student"]}')
                    break
    for course, aliases in COURSE_ALIASES.items():
        if any(re.search(rf"\b{re.escape(a)}\b", low) for a in aliases):
            slots["course"] = course
            break
    period = extract_period(low, today)
    if period:
        slots["start"], slots["end"], slots["period"] = period
    else:
        # kalau ga dikasi tau tanggal
        o, s, g = label
        if o == "persentase" or g in ("per_orang", "per_kelas") or (o == "hitung" and "student" in slots):
            slots["start"], slots["end"], slots["period"] = SEMESTER_START, today, "semester ini"
        elif g == "per_hari":
            slots["start"], slots["end"], slots["period"] = _monday(today), today, "minggu ini"
        elif "student" in slots and o == "tampilkan":
            slots["start"], slots["end"], slots["period"] = SEMESTER_START, today, "semester ini"
        else:
            slots["start"], slots["end"], slots["period"] = today, today, "hari ini"
        assumptions.append(f"waktu tidak disebut, dianggap {slots['period']}")
    return slots, assumptions


# ---------------------------------------------------------------- query 
STATUS_IN_DB = {"hadir": ("present", "late"), "tidak_hadir": ("absent",), "terlambat": ("late",)}
GROUP_COLUMN = {"per_orang": "student", "per_kelas": "course", "per_hari": "date"}
STATUS_TEXT = {"hadir": "hadir", "tidak_hadir": "tidak hadir", "terlambat": "terlambat", "semua": "tercatat"}
GROUP_TEXT = {"per_orang": "mahasiswa", "per_kelas": "kelas", "per_hari": "tanggal"}
DB_STATUS_TEXT = {"present": "hadir", "late": "terlambat", "absent": "tidak hadir (alpa)"}


class AccessDenied(Exception):
    pass


def allowed_courses(role):
    return list(COURSES) if role == "Admin" else LECTURERS[role]


def build_query(label, slots, role):
    o, s, g = label
    col = GROUP_COLUMN.get(g)
    params = {"start": slots["start"].isoformat(), "end": slots["end"].isoformat()}
    where = ["date BETWEEN :start AND :end"]
    allowed = allowed_courses(role)
    if "course" in slots:
        if slots["course"] not in allowed:
            raise AccessDenied(f"Kelas {slots['course']} bukan kelas yang Anda ajar ({', '.join(allowed)}).")
        where.append("course = :course")
        params["course"] = slots["course"]
    elif role != "Admin":
        where.append("course IN (" + ", ".join(f":c{i}" for i in range(len(allowed))) + ")")
        params.update({f"c{i}": c for i, c in enumerate(allowed)})
    if "student" in slots:
        where.append("student = :student")
        params["student"] = slots["student"]
    statuses = STATUS_IN_DB.get(s, ())
    status_in = "(" + ", ".join(f":s{i}" for i in range(len(statuses))) + ")"
    params.update({f"s{i}": v for i, v in enumerate(statuses)})
    if statuses and o != "persentase":
        where.append(f"status IN {status_in}")
    w = " WHERE " + " AND ".join(where)
    if o in ("tampilkan", "cek"):
        order = f"{col}, " if col else ""
        sql = f"SELECT date, course, student, status, arrival_time FROM attendance{w} ORDER BY {order}date, course, student LIMIT 500"
    elif o == "hitung":
        if col:
            distinct = "" if col == "student" else ", COUNT(DISTINCT student) AS n_students"
            sql = (f"SELECT {col}, COUNT(*) AS n_records{distinct} FROM attendance{w} "
                   f"GROUP BY {col} ORDER BY " + ("date" if col == "date" else "n_records DESC"))
        else:
            sql = f"SELECT COUNT(*) AS n_records, COUNT(DISTINCT student) AS n_students FROM attendance{w}"
    else:  # persentase
        select = (f"ROUND(100.0 * SUM(CASE WHEN status IN {status_in} THEN 1 ELSE 0 END) / COUNT(*), 1) AS percent, "
                  f"COUNT(*) AS n_records")
        if col:
            sql = (f"SELECT {col}, {select} FROM attendance{w} GROUP BY {col} ORDER BY "
                   + ("date" if col == "date" else "percent DESC"))
        else:
            sql = f"SELECT {select} FROM attendance{w}"
    return sql, params


def run_query(db_path, sql, params):
    # Read-only connection
    with sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True) as con:
        return pd.read_sql_query(sql, con, params=params)


# ---------------------------------------------------------------- jawaban
def _scope(slots):
    parts = []
    if "course" in slots:
        parts.append(f"di kelas {slots['course']}")
    single = slots["start"] == slots["end"] or slots["period"].startswith("tanggal")
    parts.append(slots["period"] if single
                 else f"{slots['period']} ({slots['start']:%d-%m} s.d. {slots['end']:%d-%m-%Y})")
    return " ".join(parts)


def _name_list(names):
    names = list(dict.fromkeys(names))
    if len(names) <= 8:
        return ", ".join(names)
    return ", ".join(names[:8]) + f", dan {len(names) - 8} lainnya"


def compose_answer(label, slots, result, total_in_scope):
    o, s, g = label
    status_text, scope = STATUS_TEXT.get(s, s), _scope(slots)
    who = slots.get("student")
    if total_in_scope == 0:
        return f"Tidak ada perkuliahan yang tercatat {scope}."
    if o == "cek":
        if who:
            if len(result):
                r = result.iloc[0]
                arrival = f", datang pukul {r['arrival_time']}" if r["arrival_time"] else ""
                return f"**Ya.** {who} tercatat **{DB_STATUS_TEXT[r['status']]}** di {r['course']} pada {r['date']}{arrival}."
            return f"**Tidak.** Tidak ada catatan {who} {status_text} {scope}."
        if s == "semua":
            return f"**Ya**, data presensi {scope} sudah tercatat ({total_in_scope} catatan)."
        if len(result):
            return f"**Ya**, ada {result['student'].nunique()} mahasiswa {status_text} {scope}: {_name_list(result['student'])}."
        return f"**Tidak** ada mahasiswa {status_text} {scope}."
    if o == "tampilkan":
        if not len(result):
            return f"Tidak ada mahasiswa {status_text} {scope}" + (f" atas nama {who}." if who else ".")
        if who:
            return f"Riwayat {who} {scope}: {len(result)} catatan."
        text = f"Ada **{result['student'].nunique()} mahasiswa** {status_text} {scope} ({len(result)} catatan)"
        if g != "tidak_ada":
            return text + f", dikelompokkan per {GROUP_TEXT[g]}."
        return text + f": {_name_list(result['student'])}."
    if o == "hitung":
        if g == "tidak_ada":
            r = result.iloc[0]
            if who:
                return f"{who} tercatat {status_text} **{int(r['n_records'])} kali** {scope}."
            if slots["start"] == slots["end"]:
                return f"Ada **{int(r['n_students'])} mahasiswa** {status_text} {scope} ({int(r['n_records'])} catatan)."
            return f"Ada **{int(r['n_records'])} catatan** {status_text} {scope}, dari {int(r['n_students'])} mahasiswa berbeda."
        if not len(result):
            return f"Tidak ada catatan {status_text} {scope}."
        col = GROUP_COLUMN[g]
        top = result.sort_values("n_records", ascending=False).iloc[0]
        return f"Jumlah catatan {status_text} per {GROUP_TEXT[g]} {scope}. Terbanyak: **{top[col]}** ({int(top['n_records'])} kali)."
    if o == "persentase":
        rate_text = {"hadir": "kehadiran", "tidak_hadir": "ketidakhadiran", "terlambat": "keterlambatan"}[s]
        if not len(result) or pd.isna(result.iloc[0]["percent"]):
            return "Tidak ada catatan" + (f" {who}" if who else "") + f" {scope}."
        if g == "tidak_ada":
            subject = f" {who}" if who else ""
            return (f"Persentase {rate_text}{subject} {scope}: **{result.iloc[0]['percent']}%** "
                    f"dari {int(result.iloc[0]['n_records'])} catatan.")
        col = GROUP_COLUMN[g]
        ranked = result.sort_values("percent", ascending=False)
        return (f"Persentase {rate_text} per {GROUP_TEXT[g]} {scope}. Tertinggi **{ranked.iloc[0][col]}** "
                f"({ranked.iloc[0]['percent']}%), terendah **{ranked.iloc[-1][col]}** ({ranked.iloc[-1]['percent']}%).")
    return ""


def answer(text, label, role, db_path, today):
    # label -> slots -> SQL -> result -> kalimat
    o, s, g = label
    if o == "lainnya":
        return {"answer": "Maaf, pertanyaan ini di luar data presensi. Saya bisa **menampilkan, menghitung, membuat persentase, "
                          "atau mengecek** kehadiran, keterlambatan, dan ketidakhadiran mahasiswa.",
                "slots": {}, "assumptions": [], "sql": "", "result": pd.DataFrame()}
    slots, assumptions = extract_slots(text, label, today)
    try:
        sql, params = build_query(label, slots, role)
    except AccessDenied as e:
        return {"answer": f"**Akses ditolak.** {e}", "slots": slots, "assumptions": assumptions, "sql": "",
                "result": pd.DataFrame()}
    result = run_query(db_path, sql, params)
    # no class
    scope_slots = {k: v for k, v in slots.items() if k != "student"}
    sql_all, params_all = build_query(("hitung", "semua", "tidak_ada"), scope_slots, role)
    total = int(run_query(db_path, sql_all, params_all).iloc[0]["n_records"])
    text_answer = compose_answer(label, slots, result, total)
    if o == "cek" and "student" in slots and not len(result) and total:
        sql2, params2 = build_query(("cek", "semua", "tidak_ada"), slots, role)
        actual = run_query(db_path, sql2, params2)
        if len(actual):
            r = actual.iloc[0]
            text_answer += f" Catatannya: **{DB_STATUS_TEXT[r['status']]}** di {r['course']} pada {r['date']}."
        else:
            text_answer += f" {slots['student']} tidak punya jadwal kuliah {_scope(slots)}."
    shown_sql = sql
    for k in sorted(params, key=len, reverse=True):
        shown_sql = shown_sql.replace(f":{k}", f"'{params[k]}'")
    return {"answer": text_answer, "slots": slots, "assumptions": assumptions, "sql": shown_sql, "result": result}
