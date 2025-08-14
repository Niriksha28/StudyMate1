import os
import json
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime, date, time as dtime, timedelta
from io import BytesIO
import wave
from typing import List, Dict, Any, Optional

import numpy as np


DEFAULT_STATE_PATH = os.path.join("data", "planner_state.json")


def _ensure_state_file(path: str = DEFAULT_STATE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"todos": [], "events": []}, f)


def load_planner_state(path: str = DEFAULT_STATE_PATH) -> Dict[str, Any]:
    _ensure_state_file(path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            state = json.load(f)
            state.setdefault("todos", [])
            state.setdefault("events", [])
            return state
    except Exception:
        return {"todos": [], "events": []}


def save_planner_state(state: Dict[str, Any], path: str = DEFAULT_STATE_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=2)


def add_todo_item(state: Dict[str, Any], text: str) -> None:
    if not text or not text.strip():
        return
    todo = {
        "id": str(uuid.uuid4()),
        "text": text.strip(),
        "done": False,
        "created_at": datetime.utcnow().isoformat(),
    }
    state.setdefault("todos", []).append(todo)


def toggle_todo_done(state: Dict[str, Any], todo_id: str, done: bool) -> None:
    for t in state.get("todos", []):
        if t.get("id") == todo_id:
            t["done"] = bool(done)
            return


def delete_todo_item(state: Dict[str, Any], todo_id: str) -> None:
    state["todos"] = [t for t in state.get("todos", []) if t.get("id") != todo_id]


def add_event_item(
    state: Dict[str, Any],
    title: str,
    event_date: date,
    event_time: dtime,
    duration_min: int = 60,
    notes: str = "",
    reminder_min: int = 10,
) -> None:
    if not title or not str(title).strip():
        return
    evt = {
        "id": str(uuid.uuid4()),
        "title": str(title).strip(),
        "date": event_date.isoformat(),
        "time": event_time.strftime("%H:%M"),
        "duration_min": int(duration_min),
        "notes": notes or "",
        "reminder_min": max(0, int(reminder_min)),
        "created_at": datetime.utcnow().isoformat(),
    }
    state.setdefault("events", []).append(evt)


def delete_event_item(state: Dict[str, Any], event_id: str) -> None:
    state["events"] = [e for e in state.get("events", []) if e.get("id") != event_id]


def _parse_event_datetime(evt: Dict[str, Any]) -> Optional[datetime]:
    try:
        d = datetime.fromisoformat(evt.get("date"))
        hh, mm = (evt.get("time") or "00:00").split(":")
        return datetime(d.year, d.month, d.day, int(hh), int(mm))
    except Exception:
        return None


def find_due_reminders(state: Dict[str, Any], now: Optional[datetime] = None, window_sec: int = 30) -> List[Dict[str, Any]]:
    if now is None:
        now = datetime.now()
    due: List[Dict[str, Any]] = []
    for evt in state.get("events", []):
        start = _parse_event_datetime(evt)
        if not start:
            continue
        reminder_min = int(evt.get("reminder_min", 10))
        reminder_time = start - timedelta(minutes=reminder_min)
        if 0 <= (now - reminder_time).total_seconds() <= window_sec:
            due.append(evt)
    return due


def generate_beep_wav(duration_sec: float = 0.75, freq_hz: float = 880.0, sample_rate: int = 22050) -> bytes:
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), False)
    tone = 0.5 * np.sin(2 * np.pi * freq_hz * t)
    audio = (tone * 32767).astype(np.int16)
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(audio.tobytes())
    return buf.getvalue()


