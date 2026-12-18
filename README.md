# CreditIQ: Intelligent Credit Risk & Lender Grade Analytics

## Quick Start (3 Steps)
1. Place `cleaned_loans.csv` in this exact same folder.
2. Run the full ML, statistical, financial, and visualization pipeline:
   ```bash
   pip install -r requirements.txt
   python run_all.py
   ```
3. Launch the interactive 3-tab Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

## Included Files
- `run_all.py`: Generates all 5 high-resolution (300 DPI) PNG charts, trains and calibrates M1–M4 + the AI Independent Scorer, saves all `.pkl` models, and exports all 5 `.csv` reports for Power BI.
- `app.py`: 3-tab Streamlit application (H1–H4 Hypothesis Proof, Live Borrower & Grade Toggle Simulator, and Macro Stress Testing).
- `requirements.txt`: Required Python packages.
