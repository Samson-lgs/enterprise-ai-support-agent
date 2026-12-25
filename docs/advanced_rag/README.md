# Find the page behind an answer

Start the two APIs using the [setup guide](../../README.md). From the project root in PowerShell, use a trusted local environment with Python 3.11.

```powershell
python -m pip install -e ".[ui,dev]" reportlab
python -m pytest -q tests/test_pdf_upload.py
$env:ENABLE_PDF_UPLOAD="1"
python -m streamlit run ui/app.py
```

Open **Add a PDF to shared knowledge**. Choose a trusted, non-confidential text PDF with a unique filename. Click **Index this PDF** once. Ask a question about a phrase on page 3 and check Sources for the filename and Page 3. A blank second page still counts.

The app sends extracted text to the shared knowledge service. Anyone using that index may retrieve it. Upload is off by default. Keep this demo local. It has no upload authorization or PDF sandbox. Scans need OCR. Files must be unlocked, at most 5 MB and 20 pages, with at most 100,000 characters per page.

The tests cover text extraction and limits. The manual check above also needs a running model, database and services.
