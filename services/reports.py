"""Aggregate-only admin downloads generated in memory."""
import csv
from datetime import date
from io import BytesIO, StringIO

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen.canvas import Canvas


def export_reports(agent, rag, days):
    def series(rows, keys):
        result = {}
        for row in rows:
            day = date.fromisoformat(row["day"]).isoformat()
            values = tuple(row[k] for k in keys)
            if day in result or any(type(v) is not int or v < 0 for v in values):
                raise ValueError("Invalid daily metrics")
            result[day] = values
        return result

    chats = series(agent, ("chats", "denied"))
    docs = series(rag, ("denied", "indexed", "failed"))
    dates = sorted(chats.keys() | docs.keys())
    if not chats or not docs or days not in (7, 30) or len(dates) > days:
        raise ValueError("Incomplete reporting window")
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(("Date (IST)", "Completed chats", "Agent denied", "RAG denied",
                     "Indexed", "Failed", "Indexing success (%)"))
    buffer = BytesIO()
    pdf = Canvas(buffer, pagesize=A4)
    pdf.setTitle("Support analytics")
    pdf.setFillColor(HexColor("#10304a"))
    pdf.setFont("Helvetica-Bold", 22)
    pdf.drawString(36, 787, "Support analytics")
    pdf.setFont("Helvetica", 10)
    pdf.drawString(36, 765, f"{days}-day view   /   Available dates {dates[0]} to {dates[-1]}   /   IST")
    pdf.drawString(36, 744, "Today is partial. Dashes indicate missing data or no indexing attempts for a rate.")
    pdf.setFillColor(HexColor("#126661"))
    pdf.rect(36, 704, 523, 24, fill=1, stroke=0)
    pdf.setFillColorRGB(1, 1, 1)
    pdf.setFont("Helvetica-Bold", 9)
    positions = (177, 260, 337, 407, 467, 550)
    pdf.drawString(43, 713, "Date")
    for x, label in zip(positions, ("Chats", "Agent denied", "RAG denied", "Indexed", "Failed", "Success %")):
        pdf.drawRightString(x, 713, label)
    pdf.setFont("Helvetica", 9)
    for i, day in enumerate(dates):
        denied, ok, failed = docs.get(day, (None, None, None))
        rate = None if ok is None or not (ok + failed) else round(100 * ok / (ok + failed), 1)
        values = (*chats.get(day, (None, None)), denied, ok, failed, rate)
        writer.writerow((day, *values))
        y = 690 - i * 19
        if i % 2 == 0:
            pdf.setFillColor(HexColor("#edf5f6"))
            pdf.rect(36, y-5, 523, 19, fill=1, stroke=0)
        pdf.setFillColor(HexColor("#10304a"))
        pdf.drawString(43, y, day)
        for x, value in zip(positions, values):
            pdf.drawRightString(x, y, "-" if value is None else str(value))
    pdf.drawString(36, 70, "Indexing success = indexed / (indexed + failed). Denied requests are excluded.")
    pdf.save()
    return output.getvalue().encode("utf-8-sig"), buffer.getvalue()
