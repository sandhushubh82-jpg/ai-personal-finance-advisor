# AI Personal Finance Advisor

A local Streamlit application for recording income and expenses, setting monthly budgets,
viewing category-wise spending, and receiving simple spending insights.

## Run on Windows

1. Install Python 3.10 or newer.
2. Extract this project folder.
3. Open Command Prompt in the project folder.
4. Create a virtual environment (recommended):

   `python -m venv .venv`

5. Activate it:

   `.venv\Scripts\activate`

6. Install packages:

   `pip install -r requirements.txt`

7. Start the application:

   `streamlit run app.py`

8. Open the local URL shown in the terminal (usually http://localhost:8501).

## Features

- Dashboard with income, expenses and net balance
- Add and delete transactions
- ML-assisted expense category suggestion (small illustrative demo model)
- Monthly category budgets and progress indicators
- Rule-based spending insights
- Simple next-month expense estimate based on the recent monthly average
- Local SQLite storage

## Important notes

- The category model is trained on a small set of example phrases included in `app.py`.
  It is a demonstration, not a validated production model.
- Forecasts are simple averages and should not be treated as guaranteed predictions.
- The app does not connect to bank accounts and does not provide professional financial advice.
- The database file `finance_advisor.db` is created automatically when the app first runs.
- Use only sample or anonymised financial data for classroom demonstrations.

Student: Shubhdeep Singh
University Roll No.: 2430332
Project: AI Personal Finance Advisor
