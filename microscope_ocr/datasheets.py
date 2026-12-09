"""AllDataSheet-first PDF lookup with direct document-page fallback."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import ipaddress
import json
from pathlib import Path
import re
from time import monotonic
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit
import uuid

from bs4 import BeautifulSoup
import requests


@dataclass
class DatasheetResult:
    part: str
    path: Path | None
    url: str
    fallback_url: str
    cached: bool = False
    message: str = ""


def search_url(part):
    return "https://www.alldatasheet.com/view.jsp?" + urlencode({"Searchword": part.strip()})


def is_alldatasheet(url):
    host = (urlsplit(url).hostname or "").lower()
    return host == "alldatasheet.com" or host.endswith(".alldatasheet.com")


def document_identity(url):
    if not is_alldatasheet(url):
        return None
    match = re.search(r"/datasheet-pdf/(?:pdf|view|download)/(\d+)/([^/]+)/([^/]+)\.html$", urlsplit(url).path)
    return match.groups() if match else None


def document_view_url(url):
    return re.sub(r"/datasheet-pdf/(?:pdf|download)/", "/datasheet-pdf/view/", url)


def public_url(url):
    try:
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in ("http", "https") or not host or parsed.username or parsed.password:
            return False
        if parsed.port not in (None, 80, 443) or "." not in host or host.endswith((".local", ".localhost", ".internal")):
            return False
        try:
            return ipaddress.ip_address(host).is_global
        except ValueError:
            return host != "localhost"
    except ValueError:
        return False


def unwrap_link(href, base):
    url = urljoin(base, href)
    parsed = urlsplit(url)
    if "viewer" in parsed.path.lower() or "pdfjs" in parsed.path.lower():
        embedded = parse_qs(parsed.query).get("file", [])
        if embedded:
            url = urljoin(url, embedded[0])
    return url if public_url(url) else None


def extract_links(html, base, part, *, search=False):
    """Follow AllDataSheet entries, PDF/view/download tabs, and PDF.js file URLs."""
    soup = BeautifulSoup(html, "html.parser")
    anchors = soup.select("a[href], iframe[src], embed[src], object[data], link[href]")
    normalized = re.sub(r"[^A-Z0-9]", "", part.upper())
    current_document = document_identity(base)
    found = {}
    for anchor in anchors:
        raw = anchor.get("href") or anchor.get("src") or anchor.get("data")
        if not raw:
            continue
        url = unwrap_link(raw, base)
        if not url:
            continue
        text = anchor.get_text(" ", strip=True)
        document = document_identity(url)
        if document:
            number, _, entry_part = document
            entry_part = re.sub(r"[^A-Z0-9]", "", entry_part.upper())
            if current_document and number != current_document[0]:
                continue  # Do not wander into the Similar Parts / ads sections.
            if entry_part != normalized and not entry_part.startswith(normalized):
                continue
            score = 100 if entry_part == normalized else 50
            score += 12 if "/view/" in url else 6 if "/pdf/" in url else 0
            found[url] = max(score, found.get(url, 0))
            continue
        haystack = re.sub(r"[^A-Z0-9]", "", (url + " " + text).upper())
        pdf = ".pdf" in url.lower() or anchor.get("type", "").lower() == "application/pdf"
        latest_link = (current_document is not None and anchor.name == "a"
                       and ("latest" in text.lower() or "click here" in text.lower())
                       and "latestversion" in re.sub(r"\s+", "", anchor.parent.get_text(" ").lower()))
        if latest_link:
            found[url] = 125
            continue
        if search and normalized not in haystack:
            continue
        if search and is_alldatasheet(base) and not pdf:
            continue
        if not search and not pdf:
            continue
        if not search and normalized not in haystack and "datasheet" not in re.sub(r"\s+", "", (url + text).lower()) and anchor.name not in ("iframe", "embed", "object"):
            continue
        score = 10 * pdf + 4 * (normalized in haystack) + 2 * ("datasheet" in (url + text).lower())
        found[url] = max(score, found.get(url, 0))
    return sorted(found, key=found.get, reverse=True)


def manufacturer_urls(part):
    slug = re.sub(r"[^A-Za-z0-9-]", "", part)
    if not slug or len(slug) > 60:
        return []
    # Exact part-name routes only. No package suffixes are silently stripped.
    return [f"https://www.ti.com/lit/ds/symlink/{slug.lower()}.pdf",
            f"https://www.st.com/resource/en/datasheet/{slug.lower()}.pdf",
            f"https://www.onsemi.com/pdf/datasheet/{slug.lower()}-d.pdf",
            f"https://www.analog.com/media/en/technical-documentation/data-sheets/{slug.upper()}.pdf"]


def valid_pdf(path):
    try:
        with Path(path).open("rb") as stream:
            header = stream.read(1024)
            stream.seek(max(0, Path(path).stat().st_size - 4096))
            trailer = stream.read()
        return header.lstrip(b"\xef\xbb\xbf \r\n\t").startswith(b"%PDF-") and b"%%EOF" in trailer
    except OSError:
        return False


def lookup_datasheet(part, directory, *, session=None, cancelled=lambda: False,
                     progress=lambda text: None, budget=35, max_bytes=25 * 1024 * 1024):
    part = part.strip()
    if not part or len(part) > 100:
        raise ValueError("Enter a part number of 1–100 characters")
    fallback = search_url(part)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(part.upper().encode()).hexdigest()[:12]
    slug = re.sub(r"[^A-Za-z0-9_-]", "-", part.upper())[:60].strip("-") or "datasheet"
    target = directory / f"{slug}-{key}.pdf"
    metadata_file = target.with_suffix(".json")
    if cancelled():
        raise InterruptedError("Datasheet lookup cancelled")
    if valid_pdf(target):
        try:
            data = json.loads(metadata_file.read_text(encoding="utf-8"))
            with target.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if data["part"].upper() == part.upper() and data["sha256"] == digest:
                return DatasheetResult(part, target, data["url"], data.get("document_page") or fallback, True, "Using saved PDF")
        except (OSError, ValueError, KeyError, TypeError):
            pass
    owned_session = session is None
    session = session or requests.Session()
    deadline = monotonic() + budget
    seen = set()
    landing_url = fallback

    def check():
        if cancelled():
            raise InterruptedError("Datasheet lookup cancelled")
        if monotonic() >= deadline:
            raise TimeoutError("Datasheet lookup time limit reached")

    def get(url, referer=None):
        for _ in range(5):
            check()
            if not public_url(url):
                return None
            remaining = max(0.1, deadline - monotonic())
            headers = {"User-Agent": "Microscope-OCR/0.1", "Accept": "application/pdf,text/html;q=0.8"}
            if referer:
                headers["Referer"] = referer
            response = session.get(url, stream=True, allow_redirects=False,
                                   timeout=(min(4, remaining), min(8, remaining)),
                                   headers=headers)
            if response.status_code in (301, 302, 303, 307, 308):
                next_url = urljoin(url, response.headers.get("Location", ""))
                response.close()
                if next_url == url:
                    return None
                url = next_url
                continue
            return response
        return None

    def visit(url, *, search=False, referer=None):
        response = get(url, referer)
        if response is None:
            return None, []
        temporary = directory / f".download-{uuid.uuid4().hex}.part"
        try:
            if response.status_code != 200:
                return None, []  # Includes challenges; never bypass a CAPTCHA.
            chunks = response.iter_content(chunk_size=65536)
            first = next(chunks, b"")
            if first[:1024].lstrip(b"\xef\xbb\xbf \r\n\t").startswith(b"%PDF-") and not search:
                progress(f"Downloading PDF for {part}")
                size = 0
                digest = hashlib.sha256()
                with temporary.open("xb") as stream:
                    for chunk in _with_first(first, chunks):
                        check()
                        if not chunk:
                            continue
                        size += len(chunk)
                        if size > max_bytes:
                            raise ValueError("PDF exceeds the 25 MB download limit")
                        digest.update(chunk)
                        stream.write(chunk)
                if not valid_pdf(temporary):
                    return None, []
                check()
                temporary.replace(target)
                metadata = dict(part=part, url=response.url, sha256=digest.hexdigest(),
                                document_page=landing_url if document_identity(landing_url) else None,
                                downloaded=datetime.now(timezone.utc).isoformat())
                metadata_tmp = metadata_file.with_suffix(f".{uuid.uuid4().hex}.json.tmp")
                try:
                    metadata_tmp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                    metadata_tmp.replace(metadata_file)
                finally:
                    metadata_tmp.unlink(missing_ok=True)
                return DatasheetResult(part, target, response.url, fallback, message="PDF downloaded"), []
            body = bytearray(first)
            for chunk in chunks:
                check()
                body.extend(chunk)
                if len(body) > 1_500_000:
                    break
            links = extract_links(body.decode("utf-8", errors="replace"), response.url, part, search=search)
            return None, links
        finally:
            response.close()
            temporary.unlink(missing_ok=True)

    try:
        progress(f"Searching AllDataSheet for {part}")
        try:
            _, links = visit(fallback, search=True)
        except (requests.RequestException, ValueError):
            links = []
        documents = [url for url in links if document_identity(url)]
        if documents:
            # Keep the first matching document page if the PDF requires a human
            # browser/security check. Never send the user back to a search engine.
            landing_url = document_view_url(documents[0])
            queue = deque([(landing_url, 0, fallback)])
        else:
            queue = deque((url, 0, fallback) for url in links[:3])
        attempts = 0
        while queue and attempts < 10:
            url, depth, referer = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            attempts += 1
            try:
                result, nested = visit(url, referer=referer)
                if result:
                    result.fallback_url = landing_url
                    return result
                if depth < 3:
                    queue.extendleft((link, depth + 1, url) for link in reversed(nested[:4]))
            except (requests.RequestException, ValueError):
                continue
        progress(f"Checking direct manufacturer PDFs for {part}")
        queue = deque((url, 0, None) for url in manufacturer_urls(part))
        attempts = 0
        while queue and attempts < 8:
            url, depth, referer = queue.popleft()
            if url in seen:
                continue
            seen.add(url)
            attempts += 1
            try:
                result, links = visit(url, referer=referer)
                if result:
                    return result
                if depth < 1:
                    queue.extend((link, depth + 1, url) for link in links[:3])
            except (requests.RequestException, ValueError):
                continue
    except TimeoutError:
        pass
    finally:
        if owned_session:
            session.close()
    return DatasheetResult(part, None, "", landing_url,
                           message="PDF could not be downloaded automatically; opening AllDataSheet")


def _with_first(first, chunks):
    yield first
    yield from chunks
