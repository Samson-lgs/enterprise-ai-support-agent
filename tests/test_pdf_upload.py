import unittest
from io import BytesIO

import pytest

Canvas = pytest.importorskip('reportlab.pdfgen.canvas').Canvas

from ui.pdf_upload import pdf_documents


def fixture(pages):
    stream = BytesIO()
    pdf = Canvas(stream)
    for text in pages:
        if text:
            pdf.drawString(60, 710, text)
        pdf.showPage()
    pdf.save()
    return stream.getvalue()


class UploadTests(unittest.TestCase):
    def test_page_numbers(self):
        rows = pdf_documents("VPN.pdf", fixture(["Setup", "", "Reconnect"]))
        self.assertEqual([row["section"] for row in rows], ["Page 1", "Page 3"])
        self.assertEqual(rows[1]["content"], "Reconnect")
        self.assertEqual(rows[1]["source_filename"], "VPN.pdf")

    def test_rejections(self):
        for data in [b"bad", fixture([""]), fixture(["x"] * 21), b"%PDF-" + bytes(5242880)]:
            with self.assertRaises(ValueError):
                pdf_documents("a.pdf", data)
