# AI-Powered Student Achievement Intelligence Platform

A modular college project for organizing student achievements and, in later
phases, classifying achievement descriptions, extracting document text and
details, detecting possible duplicates, and presenting analytics.

The initial supervised-learning categories are Hackathon, Competition,
Research Publication, Patent, Certification, Internship, Project, Workshop,
Sports/Cultural, and Other. The included CSV examples are illustrative sample
records, not verified claims about real students.

## Project structure

```text
achievement_platform/   Application modules (ML, preprocessing, OCR, API, UI)
app/                    Streamlit app, navigation, and pages
src/                    Backend, database, OCR, and ML integration modules
data/                   Labeled sample dataset
scripts/                Dataset validation utility
tests/                  Basic frontend integration tests
requirements.txt        Python dependencies
```

The baseline TF-IDF/logistic-regression pipeline is only defined; it has not
been trained. No model predictions or evaluation results are included.

## Setup on Windows

Open PowerShell in the project root and create/activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell prevents environment activation, either use a permitted execution
policy for your account or run the commands below with
`.venv\Scripts\python.exe` instead of `python`.

OCR requires the separate Tesseract OCR application in addition to the Python
`pytesseract` package. Install Tesseract for Windows and ensure `tesseract.exe`
is on `PATH`; otherwise configure `pytesseract.pytesseract.tesseract_cmd` in
the OCR module for its installation location.

## Validate the sample dataset

From the project root:

```powershell
python -m scripts.validate_dataset
```

To validate another CSV with the same `text,category` columns:

```powershell
python -m scripts.validate_dataset .\data\your_dataset.csv
```

The utility checks that rows are non-empty, required values are present, labels
are among the ten supported categories, and every category is represented. It
reports row counts by category; it does not train or evaluate a model.

## Initial local app commands

Start the API:

```powershell
uvicorn src.backend.main:app --reload
```

Open the Streamlit dashboard:

```powershell
streamlit run app\streamlit_app.py
```

The dashboard checks `GET /health`. Configure another API address with the
`ACHIEVEMENT_API_URL` environment variable. The current backend does not yet
provide an achievements listing endpoint, so dashboard statistics and history
are intentionally shown as unavailable rather than fabricated.

Run the frontend integration tests:

```powershell
python -m unittest tests.test_frontend
```

## Remaining setup and development

- Collect and review a larger, consistently labeled dataset before model
  training; the included examples are only for structure and validation.
- Install and verify Tesseract separately before using OCR.
- Add backend endpoints for retrieving student achievement history and profile
  statistics.
- Implement the interactive upload, achievement history, and profile pages
  after the related read endpoints and ML prediction integration are ready.
- Implement structured information extraction and duplicate candidate review.
- Add model training, train/test splitting, evaluation, and saved-model loading
  in a later phase. Do not treat classification or OCR as verification that a
  certificate or achievement is genuine.
