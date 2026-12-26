# Restaurant Tipping — Driver Analysis (StatWise AI)

Interactive analysis of restaurant tipping behaviour: what drives the tip, how much of it
is the bill versus service quality, and how segments (daypart, customer type, weather)
differ. Part of the **StatWise AI** analytics portfolio — statwiseai.com.

## Tabs

| Tab | Content |
|---|---|
| Overview | KPIs (transactions, total tipping, avg tip & rate), tip-rate distribution, weekday profile |
| Tip drivers (ML) | Random forest predicting the tip amount (€): R²/MAE/RMSE on a held-out 25%, feature importance, predicted-vs-actual |
| Segments | Avg tip & tip-rate by customer type, meal, daypart, occasion, weather, age group |
| AI assistant | Ask questions about the active dataset (aggregates only; consent + rate limit; built-in fallback without a key) |
| Data structure | Required columns, types and meanings + downloadable CSV template |

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
Windows: double-click `run_windows.bat`.

## Use your own data

Sidebar → *Upload my own data* → CSV/Excel with at least `total_bill` and `tip_amount`
(plus any of the context columns — the Data Structure tab documents all of them).
Column names are matched case/underscore-insensitively; the model retrains live.

## Optional AI

Set `GEMINI_API_KEY` (environment variable or `.streamlit/secrets.toml`) to enable the
assistant; only aggregated statistics are sent. Without a key, the tab shows the
built-in summary instead.

## Deploy

Streamlit Community Cloud (public demo): push to GitHub → main file `app.py`.
Containers: `Dockerfile` included (`docker build -t tipping .`).

---
Demo application — analytical estimates, not business guarantees.
