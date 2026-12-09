"""Deterministic datasheet discovery/download checks; no external requests."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import requests

from microscope_ocr.datasheets import extract_links, lookup_datasheet, public_url, valid_pdf, search_url

PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n" + b"% test fixture\n" * 30 + b"trailer\n<< /Root 1 0 R >>\n%%EOF\n"
URL = "https://manufacturer.example/LM358.pdf"


class Response:
    def __init__(self, url, body=b"", status=200, headers=None, broken=False):
        self.url, self.body, self.status_code = url, body, status
        self.headers = headers or {}
        self.closed = False
        self.broken = broken

    def iter_content(self, chunk_size):
        if self.broken:
            yield self.body[:40]
            raise requests.ConnectionError("transfer interrupted")
        for offset in range(0, len(self.body), chunk_size):
            yield self.body[offset:offset + chunk_size]

    def close(self):
        self.closed = True


class Session:
    def __init__(self, routes):
        self.routes, self.calls = routes, []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        value = self.routes.get(url, Response(url, status=202))
        if isinstance(value, Exception):
            raise value
        return value


class DatasheetTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.manufacturers = patch("microscope_ocr.datasheets.manufacturer_urls", return_value=[URL])
        self.manufacturers.start()

    def tearDown(self):
        self.manufacturers.stop()
        self.temp.cleanup()

    def lookup(self, session, **kwargs):
        return lookup_datasheet("LM358", self.directory, session=session, **kwargs)

    def test_pdf_download_and_case_insensitive_offline_cache(self):
        response = Response(URL, PDF, headers={"Content-Type": "application/pdf"})
        session = Session({URL: response})
        result = self.lookup(session)
        self.assertEqual(result.path.read_bytes(), PDF)
        self.assertEqual(result.url, URL)
        self.assertTrue(valid_pdf(result.path))
        self.assertTrue(response.closed)
        again = lookup_datasheet("lm358", self.directory, session=session)
        self.assertTrue(again.cached)
        self.assertEqual(again.path, result.path)
        self.assertEqual(sum(url == URL for url, _ in session.calls), 1)
        self.assertEqual(session.calls[0][0], search_url("LM358"))

    def test_html_named_pdf_is_not_saved_as_pdf(self):
        session = Session({URL: Response(URL, b"<html>Access denied: %PDF-1.4 %%EOF</html>")})
        result = self.lookup(session)
        self.assertIsNone(result.path)
        self.assertIn("alldatasheet.com", result.fallback_url)
        self.assertEqual(list(self.directory.glob("*.pdf")), [])

    def test_redirect_to_private_address_is_not_followed(self):
        session = Session({URL: Response(URL, status=302, headers={"Location": "http://127.0.0.1/admin.pdf"})})
        result = self.lookup(session)
        self.assertIsNone(result.path)
        self.assertFalse(any("127.0.0.1" in url for url, _ in session.calls))

    def test_public_redirect_and_mislabelled_pdf_content(self):
        destination = "https://cdn.example/LM358-document"
        session = Session({URL: Response(URL, status=302, headers={"Location": destination}),
                           destination: Response(destination, PDF, headers={"Content-Type": "application/octet-stream"})})
        result = self.lookup(session)
        self.assertEqual(result.url, destination)
        self.assertTrue(result.path.is_file())
        self.assertTrue(all(not call[1]["allow_redirects"] for call in session.calls))

    def test_alldatasheet_result_and_embedded_pdf_are_followed_first(self):
        entry = "https://www.alldatasheet.com/datasheet-pdf/view/123/TI/LM358.html"
        target = "https://www.alldatasheet.com/data/LM358.pdf"
        html = b'<a href="/datasheet-pdf/pdf/123/TI/LM358.html">LM358 datasheet</a>'
        viewer = b'<iframe src="/pdfjsview/web/viewer.html?file=%2Fdata%2FLM358.pdf"></iframe>'
        session = Session({search_url("LM358"): Response(search_url("LM358"), html),
                           entry: Response(entry, viewer), target: Response(target, PDF)})
        result = self.lookup(session)
        self.assertEqual(result.url, target)
        self.assertTrue(result.path.is_file())
        self.assertFalse(any(url == URL for url, _ in session.calls))
        self.assertEqual(result.fallback_url, entry)
        self.assertEqual(next(options for url, options in session.calls if url == target)["headers"]["Referer"], entry)

    def test_browser_check_opens_the_matching_entry_not_another_search(self):
        entry = "https://www.alldatasheet.com/datasheet-pdf/view/123/TI/LM358.html"
        html = b'<a href="/datasheet-pdf/pdf/123/TI/LM358.html">LM358 datasheet</a>'
        session = Session({search_url("LM358"): Response(search_url("LM358"), html),
                           entry: Response(entry, status=403), URL: Response(URL, status=404)})
        result = self.lookup(session)
        self.assertIsNone(result.path)
        self.assertEqual(result.fallback_url, entry)

    def test_exact_entry_beats_similar_parts_and_stays_on_same_document(self):
        base = "https://www.alldatasheet.com/datasheet-pdf/view/123/TI/LM358.html"
        html = ('<a href="/datasheet-pdf/pdf/999/OTHER/LM358N.html">LM358N</a>'
                '<a href="/datasheet-pdf/pdf/123/TI/LM358.html">LM358</a>')
        links = extract_links(html, search_url("LM358"), "LM358", search=True)
        self.assertIn("/123/", links[0])
        self.assertEqual(extract_links(html, base, "LM358"), [base.replace("/view/", "/pdf/")])

    def test_pdf_link_on_matching_product_page_is_followed(self):
        target = "https://manufacturer.example/files/specification.pdf"
        html = b'<a href="/privacy.pdf">Privacy policy</a><a href="/files/specification.pdf">LM358 Data sheet</a>'
        result = self.lookup(Session({URL: Response(URL, html), target: Response(target, PDF)}))
        self.assertEqual(result.url, target)

    def test_partial_or_oversized_download_leaves_no_temporary_files(self):
        for response, options in ((Response(URL, PDF, broken=True), {}), (Response(URL, PDF), {"max_bytes": 20})):
            with self.subTest(options=options):
                result = self.lookup(Session({URL: response}), **options)
                self.assertIsNone(result.path)
                self.assertEqual(list(self.directory.iterdir()), [])

    def test_cancel_never_opens_fallback_or_keeps_partial_download(self):
        cancelled = []
        def progress(message):
            if message.startswith("Downloading"):
                cancelled.append(True)
        with self.assertRaises(InterruptedError):
            self.lookup(Session({URL: Response(URL, PDF)}), cancelled=lambda: bool(cancelled), progress=progress)
        self.assertEqual(list(self.directory.iterdir()), [])

    def test_changed_cache_is_redownloaded(self):
        first = self.lookup(Session({URL: Response(URL, PDF)}))
        first.path.write_bytes(PDF.replace(b"fixture", b"changed"))
        session = Session({URL: Response(URL, PDF)})
        result = self.lookup(session)
        self.assertFalse(result.cached)
        self.assertEqual(result.path.read_bytes(), PDF)
        self.assertEqual(sum(url == URL for url, _ in session.calls), 1)

    def test_search_challenge_or_network_failure_returns_browser_fallback(self):
        result = self.lookup(Session({URL: requests.Timeout("offline")}))
        self.assertIsNone(result.path)
        self.assertIn("LM358", result.fallback_url)
        self.assertIn("alldatasheet.com", result.fallback_url)

    def test_unsafe_and_unrelated_links_are_rejected(self):
        for url in ("file:///etc/passwd", "http://localhost/test", "http://10.0.0.1/x", "https://example.local/x", "javascript:alert(1)"):
            self.assertFalse(public_url(url), url)
        html = '<a class="result__a" href="https://vendor.example/NE555.pdf">NE555 datasheet</a>'
        self.assertEqual(extract_links(html, search_url("LM358"), "LM358", search=True), [])


if __name__ == "__main__":
    unittest.main()
