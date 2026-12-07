# AI-Powered Student Achievement Intelligence Platform

A modular college project for submitting, classifying, and organizing student
achievements. The application uses a FastAPI backend for prediction, document
processing, and SQLite persistence, with a Streamlit frontend for submission,
analytics, history, and student profiles.

Supported categories are Hackathon, Competition, Research Publication, Patent,
Certification, Internship, Project, Workshop, Sports/Cultural, and Other.
Classification and OCR results are informational; neither establishes that a
certificate or achievement is authentic.

## Windows setup

Open PowerShell in the project root:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents virtual-environment activation, use
`.venv\Scripts\python.exe` and `.venv\Scripts\uvicorn.exe` in place of
`python` and `uvicorn`.

### OCR setup

Text submissions and text-based PDFs work without Tesseract. Image uploads and
scanned PDFs require the separate Tesseract OCR executable on the machine
running the backend. Install Tesseract for Windows and add `tesseract.exe` to
that machine's `PATH`. If it is not installed, image OCR is unavailable; OCR
does not verify document authenticity.

## Run the application

Start the backend in one PowerShell terminal:

```powershell
uvicorn src.backend.main:app --reload
```

Start Streamlit in a second terminal:

```powershell
streamlit run app\streamlit_app.py
```

Or launch both backend and frontend in a single command (also used for one-click
Streamlit Community Cloud deployment):

```powershell
streamlit run streamlit_cloud_app.py
```

The frontend defaults to `http://127.0.0.1:8000`. Configure another backend
URL with `BACKEND_URL`, or enter it in the Streamlit sidebar:

```powershell
$env:BACKEND_URL = "http://127.0.0.1:8000"
```

The API stores records in `data\achievements.db` by default and automatically
seeds synthetic demo records (15 students with `12xxxxxx` registration numbers
and 26 achievements) if the default database is empty. You can also seed or
reset the default database manually:

```powershell
python -m src.database.seed --force
```

Set `ACHIEVEMENT_DB_PATH` to use another SQLite file.

## Tests

With the project environment active, run the complete test suite:

```powershell
python -m unittest tests.test_frontend
python -m unittest tests.test_backend
python -m unittest tests.test_ml
```

Or run all three modules in one command:

```powershell
python -m unittest tests.test_frontend tests.test_backend tests.test_ml
```

The test suites use mocked HTTP for frontend client tests and isolated SQLite
databases for backend tests; a running server is not required.

## Project layout

```text
app/                    Streamlit application, pages, API client, recommendations
src/backend/            FastAPI application, routes, and response schemas
src/database/           SQLite persistence
src/duplicate/          Similarity-based duplicate detection
src/extraction/         Achievement metadata extraction
src/ml/                 Text classification and prediction
src/ocr/                PDF and image text extraction
data/                   Sample and processed datasets; default SQLite database
models/                 Saved classifier artifacts
tests/                  Frontend, backend, and ML tests
```
