"""Actions the assistant is allowed to take. The model never touches the database directly."""
import sqlite3
from datetime import datetime

SLOTS = ["10:00", "11:00", "12:00", "14:00", "15:00", "16:00", "17:00"]


def _check_date(date):
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except (TypeError, ValueError):
        raise ValueError("date must look like 2026-12-01")


class BookingStore:
    def __init__(self, path=":memory:"):
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS bookings ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, date TEXT NOT NULL, "
            "time TEXT NOT NULL, UNIQUE (date, time))"
        )
        self.conn.commit()

    def free_slots(self, date):
        _check_date(date)
        taken = {r[0] for r in self.conn.execute("SELECT time FROM bookings WHERE date = ?", (date,))}
        return [s for s in SLOTS if s not in taken]

    def book(self, name, date, time):
        _check_date(date)
        if not name or not str(name).strip():
            raise ValueError("a name is required")
        if time not in SLOTS:
            raise ValueError("time must be one of: " + ", ".join(SLOTS))
        try:
            with self.conn:
                cur = self.conn.execute(
                    "INSERT INTO bookings (name, date, time) VALUES (?, ?, ?)", (name.strip(), date, time)
                )
        except sqlite3.IntegrityError:
            raise ValueError("that slot is already taken")      # the UNIQUE rule prevents double booking
        return cur.lastrowid


TOOL_SCHEMAS = [
    {
        "name": "check_availability",
        "description": "List the free appointment times on a date.",
        "input_schema": {
            "type": "object",
            "properties": {"date": {"type": "string", "description": "YYYY-MM-DD"}},
            "required": ["date"],
        },
    },
    {
        "name": "book_appointment",
        "description": "Book an appointment. Only call this once the customer gave name, date and time.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "date": {"type": "string", "description": "YYYY-MM-DD"},
                "time": {"type": "string", "description": "HH:MM"},
            },
            "required": ["name", "date", "time"],
        },
    },
]


def run_tool(store, name, args):
    """Run a tool the model asked for. Always returns a dict; errors never crash the chat."""
    try:
        if name == "check_availability":
            return {"ok": True, "date": args["date"], "free_slots": store.free_slots(args["date"])}
        if name == "book_appointment":
            booking_id = store.book(args["name"], args["date"], args["time"])
            return {"ok": True, "booking_id": booking_id, "name": args["name"],
                    "date": args["date"], "time": args["time"]}
        return {"ok": False, "error": f"unknown tool: {name}"}
    except (ValueError, KeyError) as error:
        return {"ok": False, "error": str(error)}
