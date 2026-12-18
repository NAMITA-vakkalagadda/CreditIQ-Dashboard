# CreditIQ Streamlit dashboard

Files: app.py, credit_risk_dataset.csv, requirements.txt (keep all three in one folder).

Windows (PowerShell or Command Prompt), inside this folder:

    py -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

If `streamlit` is not recognised, use `py -m streamlit run app.py`.
The first launch trains the models (about a minute), then everything is cached.

To put it online: push these three files to a GitHub repo and deploy on Streamlit Community Cloud (app file: app.py).
