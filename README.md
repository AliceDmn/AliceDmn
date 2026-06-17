# Firm Pulse Survey Dashboard

Ultra-simple Streamlit dashboard for the **Firm Pulse Survey - May 2026**.

The dashboard is focused on **Tech Ecosystem colleagues** and shows:

- % agreeing to the monthly question
- % reporting good or great sentiment
- Key themes from the free-text responses
- A clearly labeled raw free-text download: **purple data, please do not share**

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then upload the Excel survey file in the browser.

## Excel file expectations

The app tries to auto-detect:

- The cohort column containing `Tech Ecosystem colleagues`
- The monthly question agreement column
- The sentiment column
- The free-text/comment column

If the automatic mapping is not right, open **Data mapping** in the sidebar and select the right columns.
