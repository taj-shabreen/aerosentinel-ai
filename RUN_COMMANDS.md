# Run commands

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                   # Windows: copy .env.example .env   -> then put GEMINI_API_KEY in .env

python main.py demo --fresh            # process the bundled sample scenario (real YOLO)
streamlit run dashboard/app.py         # dashboard at http://localhost:8501
python main.py ask "Show all truck observations"
pytest -q                              # full test suite (~95 tests, about 1-2 minutes)
python docs/build_report.py            # regenerate docs/technical_report.pdf from your own run + test log
```
