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
            db.execute("""CREATE TABLE IF NOT EXISTS component_datasheets (
                scan_id TEXT NOT NULL, component TEXT NOT NULL, part TEXT NOT NULL COLLATE NOCASE,
                filename TEXT NOT NULL, url TEXT NOT NULL, saved TEXT NOT NULL,
                PRIMARY KEY (scan_id, component, part)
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

    def save(self, result, settings: dict, *, previous_id=None) -> dict:
        scan_id = uuid.uuid4().hex
        directory = self.directory(scan_id)
        pending = self.scans / f".pending-{scan_id}"
        pending.mkdir()
        created = datetime.now(timezone.utc).isoformat()
        record = dict(id=scan_id, created=created, source=result.source,
                      part=next(iter(result.reading.candidates), ""), text=result.reading.text,
                      notes="", method=result.method, confidence=result.reading.confidence,
                      elapsed=result.elapsed)
        if result.metadata.get("component_type") in ("resistor_board", "inspection"):
            record["notes"] = result.metadata.get("board_notes", "")
        try:
            images = {"original.png": result.original, "annotated.png": result.annotated,
                      "crop.png": result.crop, "ocr-input.png": result.reading.processed}
            if result.mask is not None:
                images["mask.png"] = result.mask
            for name, pixels in result.artifacts.items():
                if not re.fullmatch(r"(?:resistors/R|components/[UR])[1-9]\d*-(?:crop|ocr|mask)\.png", name):
                    raise ValueError("Invalid component artifact filename")
                images[name] = pixels
            for name, pixels in images.items():
                (pending / name).parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(pending / name), pixels):
                    raise OSError(f"Could not save {name}")
            version = 2 if result.metadata.get("component_type") == "inspection" else 1
            metadata = dict(schema_version=version, **record, raw_text=result.reading.text,
                            candidates=result.reading.candidates, rotation=result.reading.rotation,
                            preprocessing=result.reading.variant, settings=settings,
                            segmentation=result.metadata, files=list(images))
            (pending / "results.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            pending.rename(directory)
            with self.connect() as db:
                db.execute("""INSERT INTO scans
                    (id,created,source,part,text,notes,method,confidence,elapsed)
                    VALUES (:id,:created,:source,:part,:text,:notes,:method,:confidence,:elapsed)""", record)
                if previous_id and version == 2:
                    self._carry_attachments(db, previous_id, scan_id, result.metadata["components"])
        except Exception:
            shutil.rmtree(pending, ignore_errors=True)
            shutil.rmtree(directory, ignore_errors=True)
            raise
        return record

    def _carry_attachments(self, db, previous_id, scan_id, components):
        for component in components:
            if component["kind"] != "IC" or not component["confirmed"]:
                continue
            ref, part = component["ref"], component["part"]
            query = """INSERT OR IGNORE INTO component_datasheets
                         (scan_id,component,part,filename,url,saved)
                       SELECT ?,component,part,filename,url,saved FROM component_datasheets
                       WHERE scan_id=? AND component=? AND part=? COLLATE NOCASE"""
            copied = db.execute(query, (scan_id, previous_id, ref, part))
            if copied.rowcount == 0 and ref == "U1":
                db.execute("""INSERT OR IGNORE INTO component_datasheets
                              (scan_id,component,part,filename,url,saved)
                              SELECT ?,?,part,filename,url,saved FROM datasheets
                              WHERE scan_id=? AND part=? COLLATE NOCASE""", (scan_id, ref, previous_id, part))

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
                """SELECT '' AS component,part,filename,url,saved FROM datasheets WHERE scan_id=?
                   UNION ALL
                   SELECT component,part,filename,url,saved FROM component_datasheets WHERE scan_id=?
                   ORDER BY saved""", (scan_id, scan_id)).fetchall()]
        return data

    def attach_datasheet(self, scan_id, part, path, url, *, component=None):
        from .datasheets import valid_pdf

        path = Path(path).resolve()
        expected = (self.root / "datasheets").resolve()
        if path.parent != expected or not valid_pdf(path):
            raise ValueError("The datasheet must be a downloaded PDF in this library")
        if component:
            entries = self.details(scan_id)["segmentation"].get("components", [])
            if not any(item["ref"] == component and item["kind"] == "IC" and item["confirmed"]
                       and item["part"].casefold() == part.strip().casefold() for item in entries):
                raise ValueError("This part number does not match the saved component.")
        else:
            self.get(scan_id)
        saved = datetime.now(timezone.utc).isoformat()
        with self.connect() as db:
            if component:
                db.execute("""INSERT OR REPLACE INTO component_datasheets (scan_id,component,part,filename,url,saved)
                    VALUES (?,?,?,?,?,?)""", (scan_id, component, part.strip(), path.name, url, saved))
            else:
                db.execute("""INSERT OR REPLACE INTO datasheets (scan_id,part,filename,url,saved)
                    VALUES (?,?,?,?,?)""", (scan_id, part.strip(), path.name, url, saved))

    def datasheet(self, scan_id, part, *, component=None):
        from .datasheets import valid_pdf
        with self.connect() as db:
            if component:
                row = db.execute("""SELECT filename,url FROM component_datasheets
                    WHERE scan_id=? AND component=? AND part=? COLLATE NOCASE""",
                    (scan_id, component, part.strip())).fetchone()
            else:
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
        staging = target.with_name(f".export-{uuid.uuid4().hex}")
        try:
            shutil.copytree(self.directory(scan_id), staging)
            for sheet in data["datasheets"]:
                source = self.root / "datasheets" / sheet["filename"]
                if source.parent.resolve() != (self.root / "datasheets").resolve() or not source.is_file():
                    sheet["available"] = False
                    continue
                (staging / "datasheets").mkdir(exist_ok=True)
                shutil.copyfile(source, staging / "datasheets" / source.name)
                sheet["file"] = f"datasheets/{source.name}"
                sheet["available"] = True
            if data["segmentation"].get("component_type") == "inspection":
                self.export_components(data, staging / "components.csv")
                data["files"].append("components.csv")
            (staging / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            staging.rename(target)
        except Exception:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return target

    @staticmethod
    def export_components(data, destination):
        fields = ("reference", "type", "status", "part", "marking", "ohms", "tolerance_percent",
                  "code", "bands", "angle_degrees", "crop", "ocr_input", "pdf")
        attachments = {(doc["component"], doc["part"].casefold()): doc["file"]
                       for doc in data["datasheets"] if doc.get("available")}
        with Path(destination).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for item in data["segmentation"]["components"]:
                unread = item["status"] == "Unread"
                value = {} if unread else item["value"] or {}
                row = dict(reference=item["ref"], type=item["kind"], status=item["status"], part="" if unread else item["part"],
                           marking=item["marking"], ohms=value.get("ohms"), tolerance_percent=value.get("tolerance_percent"),
                           code=item["code"], bands=" ".join(color or "?" for color in item["bands"]) if item["kind"] == "THT" else "",
                           angle_degrees=item["region"]["angle"], crop=item["crop_file"], ocr_input=item["ocr_file"],
                           pdf=attachments.get((item["ref"], item["part"].casefold()), ""))
                writer.writerow(protect_csv(row))

    def export_csv(self, destination: Path):
        fields = ["created", "part", "text", "notes", "source", "confidence", "method", "id"]
        with self.connect() as db:
            rows = db.execute("SELECT * FROM scans ORDER BY created DESC").fetchall()
        with Path(destination).open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                values = {key: row[key] for key in fields}
                writer.writerow(protect_csv(values))


def protect_csv(values):
    # Keep part names and OCR text from being interpreted as formulas.
    return {key: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value
            for key, value in values.items()}
