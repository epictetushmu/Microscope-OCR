"""Local SQLite library and original scan artifacts. No account or service."""

from __future__ import annotations

from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
import uuid

import cv2


class ScanLibrary:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.scans = self.root / "scans"
        self.scans.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "library.sqlite3"
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS scans (
                id TEXT PRIMARY KEY, created TEXT NOT NULL, source TEXT NOT NULL,
                part TEXT NOT NULL, text TEXT NOT NULL, notes TEXT NOT NULL DEFAULT '',
                method TEXT NOT NULL, confidence REAL NOT NULL, elapsed REAL NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS scans_created ON scans(created DESC)")
            db.execute("""CREATE TABLE IF NOT EXISTS datasheets (
                scan_id TEXT NOT NULL, part TEXT NOT NULL COLLATE NOCASE,
                filename TEXT NOT NULL, url TEXT NOT NULL, saved TEXT NOT NULL,
                PRIMARY KEY (scan_id, part)
            )""")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def directory(self, scan_id: str) -> Path:
        if not re.fullmatch(r"[a-f0-9]{32}", scan_id):
            raise ValueError("Invalid scan identifier")
        return self.scans / scan_id

    def save(self, result, settings: dict) -> dict:
        scan_id = uuid.uuid4().hex
        directory = self.directory(scan_id)
        pending = self.scans / f".pending-{scan_id}"
        pending.mkdir()
        created = datetime.now(timezone.utc).isoformat()
        record = dict(id=scan_id, created=created, source=result.source,
                      part=next(iter(result.reading.candidates), ""), text=result.reading.text,
                      notes="", method=result.method, confidence=result.reading.confidence,
                      elapsed=result.elapsed)
        try:
            images = {"original.png": result.original, "annotated.png": result.annotated,
                      "crop.png": result.crop, "ocr-input.png": result.reading.processed}
            if result.mask is not None:
                images["mask.png"] = result.mask
            for name, pixels in images.items():
                if not cv2.imwrite(str(pending / name), pixels):
                    raise OSError(f"Could not save {name}")
            metadata = dict(schema_version=1, **record, raw_text=result.reading.text,
                            candidates=result.reading.candidates, rotation=result.reading.rotation,
                            preprocessing=result.reading.variant, settings=settings,
                            segmentation=result.metadata, files=list(images))
            (pending / "results.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            pending.rename(directory)
            with self.connect() as db:
                db.execute("""INSERT INTO scans
                    (id,created,source,part,text,notes,method,confidence,elapsed)
                    VALUES (:id,:created,:source,:part,:text,:notes,:method,:confidence,:elapsed)""", record)
        except Exception:
            shutil.rmtree(pending, ignore_errors=True)
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return record

    def get(self, scan_id: str) -> dict:
        with self.connect() as db:
            row = db.execute("SELECT * FROM scans WHERE id = ?", (scan_id,)).fetchone()
        if row is None:
            raise KeyError("This scan is no longer in the library")
        return dict(row)

    def list(self, query: str = "", limit: int = 500) -> list[dict]:
        with self.connect() as db:
            rows = db.execute("""SELECT * FROM scans
                WHERE part LIKE ? OR text LIKE ? OR notes LIKE ? OR source LIKE ?
                ORDER BY created DESC LIMIT ?""", (*(f"%{query}%",) * 4, limit)).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> int:
        with self.connect() as db:
            return db.execute("SELECT COUNT(*) FROM scans").fetchone()[0]

    def update(self, scan_id: str, *, part: str, text: str, notes: str):
        with self.connect() as db:
            result = db.execute("UPDATE scans SET part=?,text=?,notes=? WHERE id=?",
                                (part, text, notes, scan_id))
            if result.rowcount != 1:
                raise KeyError("Scan not found")

    def details(self, scan_id: str) -> dict:
        data = json.loads((self.directory(scan_id) / "results.json").read_text(encoding="utf-8"))
        data.update(self.get(scan_id))  # SQLite holds the latest human corrections.
        with self.connect() as db:
            data["datasheets"] = [dict(row) for row in db.execute(
                "SELECT part,filename,url,saved FROM datasheets WHERE scan_id=? ORDER BY saved", (scan_id,)).fetchall()]
        return data

    def attach_datasheet(self, scan_id, part, path, url):
        self.get(scan_id)
        from .datasheets import valid_pdf

        path = Path(path).resolve()
        expected = (self.root / "datasheets").resolve()
        if path.parent != expected or not valid_pdf(path):
            raise ValueError("The datasheet must be a downloaded PDF in this library")
        with self.connect() as db:
            db.execute("""INSERT OR REPLACE INTO datasheets (scan_id,part,filename,url,saved)
                VALUES (?,?,?,?,?)""", (scan_id, part.strip(), path.name, url, datetime.now(timezone.utc).isoformat()))

    def datasheet(self, scan_id, part):
        from .datasheets import valid_pdf
        with self.connect() as db:
            row = db.execute("SELECT filename,url FROM datasheets WHERE scan_id=? AND part=? COLLATE NOCASE",
                             (scan_id, part.strip())).fetchone()
        if row is None:
            return None
        path = self.root / "datasheets" / row["filename"]
        if path.parent.resolve() != (self.root / "datasheets").resolve():
            return None
        return dict(path=path, url=row["url"]) if valid_pdf(path) else None

    def export(self, scan_id: str, destination: Path) -> Path:
        data = self.details(scan_id)
        slug = re.sub(r"[^A-Za-z0-9_-]", "-", data["part"]).strip("-")[:50] or "unidentified"
        target = Path(destination) / f"{slug}-{scan_id[:8]}"
        if target.exists():
            target = Path(destination) / f"{slug}-{scan_id[:8]}-{uuid.uuid4().hex[:6]}"
        shutil.copytree(self.directory(scan_id), target)
        for sheet in data["datasheets"]:
            source = self.root / "datasheets" / sheet["filename"]
            if source.parent.resolve() != (self.root / "datasheets").resolve() or not source.is_file():
                sheet["available"] = False
                continue
            (target / "datasheets").mkdir(exist_ok=True)
            shutil.copyfile(source, target / "datasheets" / source.name)
            sheet["file"] = f"datasheets/{source.name}"
            sheet["available"] = True
        (target / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return target

    def export_csv(self, destination: Path):
        fields = ["created", "part", "text", "notes", "source", "confidence", "method", "id"]
        with self.connect() as db:
            rows = db.execute("SELECT * FROM scans ORDER BY created DESC").fetchall()
        with Path(destination).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                values = {key: row[key] for key in fields}
                # Prevent OCR text being interpreted as a spreadsheet formula.
                for key, value in values.items():
                    if isinstance(value, str) and value.startswith(("=", "+", "-", "@")):
                        values[key] = "'" + value
                writer.writerow(values)
