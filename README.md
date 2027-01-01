# ECOCAST AI — Intelligent Building Energy Prediction & Management Platform

A machine-learning-powered web application that analyses historical electricity consumption, **forecasts future demand**,
**detects unusual consumption**, **estimates electricity cost**, and produces **actionable, transparent recommendations**
to help building managers cut energy waste and carbon emissions.

Built with Python, Streamlit, scikit-learn and Plotly. Every number on screen comes from the loaded data or from an
explicitly labelled, documented assumption — nothing is hard-coded to look good.

![Overview dashboard](docs/screenshots/01-overview.png)

---

## Contents
1. [Problem statement](#problem-statement) · 2. [Objectives](#objectives) · 3. [Key features](#key-features) ·
4. [Technology stack](#technology-stack) · 5. [System architecture](#system-architecture) · 6. [Dataset](#dataset-source-and-licence) ·
7. [ML methodology](#machine-learning-methodology) · 8. [Model evaluation](#model-evaluation) · 9. [Installation](#installation-step-by-step-for-beginners) ·
10. [Running the app](#running-the-application) · 11. [Using the app](#a-5-minute-tour) · 12. [Tests](#running-the-tests) ·
13. [Screenshots](#screenshots) · 14. [Limitations](#limitations-and-scientific-honesty) · 15. [Future work](#future-improvements) ·
16. [Applications](#research-and-business-applications)

## Problem statement
Buildings account for roughly a third of global final energy use, and a large share of that is wasted: equipment left on
overnight, poorly scheduled HVAC, avoidable demand peaks. Facility managers usually have meter data but lack tools that turn it
into (a) a trustworthy forecast, (b) early warning of abnormal behaviour, and (c) a business case — money and CO₂ saved —
for action.

## Objectives
- Forecast hourly, daily, weekly and monthly electricity demand with properly validated ML models.
- Detect statistically unusual consumption and clearly separate it from *confirmed* faults.
- Translate consumption into cost, budget status and per-m² / per-occupant indicators.
- Generate recommendations whose savings are computed from the building's own data and visible assumptions.
- Quantify carbon impact with a configurable, documented emission factor.
- Be usable by non-programmers: upload a CSV, click, download a report.

## Key features
| Area | What it does |
|---|---|
| **Overview** | 6 KPI cards (energy, daily average, predicted next day, monthly cost, savings opportunity, CO₂) + 7 interactive charts, date and building filters |
| **Energy Analytics** | Hourly→monthly trends with rolling averages, heatmaps, period-vs-period comparison, building overlay |
| **AI Energy Forecast** | 24 h / 7 d / 30 d forecasts, hourly/daily/weekly views, 90 % intervals (only where statistically justified), actual-vs-predicted back-test, full model comparison dashboard, feature importance |
| **Consumption Analysis** | Operating vs off-hours, baseload vs variable load, seasonal and weekday patterns, load-duration curve, sub-metered end uses |
| **Building Management** | Add / edit / delete buildings, six categories, area, floors, occupancy, flat or time-of-use tariffs, budgets, per-building tracking and comparison |
| **Cost & Financial** | What-if tariff editor with instant recalculation, daily/monthly/annual cost, cost per m² and per occupant, budget monitoring, projected bill, peak vs off-peak split — *measured* vs *estimated* always labelled |
| **AI Recommendations** | Problem → supporting data → action → kWh, cost and CO₂ saving → priority, with the calculation basis shown |
| **Sustainability** | Monthly/annual footprint, trend, year-over-year, efficiency indicators vs benchmark, progress to a reduction target |
| **Anomaly Detection** | Isolation Forest + robust seasonal statistics; expected range, deviation %, severity, hedged explanation; event inspector |
| **Reports & Export** | Monthly, annual, forecast and building-comparison **PDF** reports; **CSV** exports |
| **Dataset Management** | One-click real UCI dataset, CSV upload wizard (column mapping, units, validation, cleaning options), quality report, dataset library, download |
| **Settings** | Currency, default tariffs, emission factor + source, detection thresholds, recommendation assumptions, benchmarks |

## Technology stack
- **Frontend:** Streamlit with custom CSS (cream, orange, blue and black design system), Plotly charts, a few HTML components
- **Backend / data:** Python, pandas, NumPy, PyArrow (Parquet storage)
- **Machine learning:** scikit-learn (Linear Regression, Decision Tree, Random Forest, Gradient Boosting, Isolation Forest), Joblib
- **Storage:** SQLite (buildings, settings, dataset registry), Parquet (cleaned hourly data), Joblib (models)
- **Reports:** ReportLab (PDF), matplotlib (report charts), pandas (CSV)
- **Testing:** pytest (89 tests)

Tested with Python 3.13 and the versions listed in `requirements-tested.txt`. `requirements.txt` states minimum versions.

## System architecture
```
                ┌────────────────────────────── Streamlit UI (app.py) ───────────────────────────┐
                │  sidebar: navigation · building filter · date filter · user profile            │
                │  views/  overview · analytics · forecasting · consumption · buildings ·        │
                │          financial_analysis · recommendations · sustainability ·               │
                │          anomaly_detection · reports · dataset_management · settings           │
                └───────────────┬────────────────────────────────────────────────────────────────┘
                                │ uses (no business logic in the UI)
      ┌─────────────────────────┴──────────────────────────────────────────────────────────────┐
      │ src/ui.py (theme, cards, cached access)   src/charts.py (Plotly figures)               │
      │ src/services.py  (scope, KPIs, costs, report context)                                  │
      ├────────────────┬──────────────────┬─────────────────┬──────────────────┬───────────────┤
      │ data_loader    │ preprocessing    │ feature_        │ model_training   │ forecasting   │
      │ (UCI, CSV)     │ (clean → hourly) │ engineering     │ (5 models, eval) │ (future, CIs) │
      ├────────────────┼──────────────────┼─────────────────┼──────────────────┼───────────────┤
      │ anomaly_       │ recommendation_  │ financial_      │ sustainability   │ report_       │
      │ detection      │ engine           │ engine          │                  │ generator     │
      └───────┬────────┴──────────────────┴─────────────────┴──────────────────┴───────┬───────┘
              │                                                                       │
     SQLite  database/ecocast.db   ·   Parquet  data/processed/   ·   Joblib  models/   ·   PDF/CSV downloads
```
```
ecocast-ai/
├── app.py                  entry point: theme, sidebar, filters, navigation
├── requirements.txt        minimum dependency versions (requirements-tested.txt = exact tested versions)
├── .streamlit/config.toml  light cream-orange-blue Streamlit theme
├── config/settings.py      palette, building profiles, defaults, ML constants, dataset provenance
├── database/db.py          SQLite: buildings, settings, dataset registry (+ validation)
├── views/                  one file per page (12 pages)
├── src/                    all logic: loading, cleaning, features, models, forecasting, anomalies,
│                           recommendations, finance, sustainability, reports, UI helpers
├── data/{raw,processed}/   downloaded + cleaned data (created at run time)
├── models/                 trained models (Joblib) + evaluation results (created at run time)
├── assets/                 logo files
├── docs/screenshots/       screenshots used in this README
└── tests/                  pytest suite
```
(The pages live in `views/` rather than `pages/` on purpose: a folder named `pages/` makes Streamlit add its own automatic menu.)

## Dataset source and licence
**Primary dataset — UCI *Individual Household Electric Power Consumption*** (real measurements)
- Source: <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>
- Authors: Georges Hebrail & Alice Berard (EDF R&D, Clamart, France) · DOI [10.24432/C58K54](https://doi.org/10.24432/C58K54)
- **Licence: Creative Commons Attribution 4.0 (CC BY 4.0)** — please cite the authors if you publish results.
- Content: one household in Sceaux (near Paris), one reading per minute, Dec 2006 – Nov 2010 (~2.07 million rows, ~1.25 % missing,
  marked `?`). Global active power in kW; three sub-meters (kitchen, laundry, water-heater & A/C) in Wh.
- **How ECOCAST AI uses it:** active power (kW, 1-minute average) → energy (kWh) → summed per hour; short gaps (≤ 3 h) interpolated and flagged,
  longer gaps left missing; duplicates removed; extreme outliers capped (configurable); sub-meters kept as extra columns.
  The raw file is never modified.

**Offline demo data.** If there is no internet connection the app starts with a clearly labelled **synthetic** dataset
(3 buildings, 2 years, `src/sample_data.py`). It carries a "DEMO" banner on every page and in every PDF, and contains four deliberately
injected events so the anomaly detector can be demonstrated. It is **not** real data — replace it as soon as you can
(Dataset Management → *Real dataset (UCI)*).

**Other sources** that fit the CSV upload wizard: Building Data Genome Project 2, ASHRAE Great Energy Predictor III (Kaggle),
Open Power System Data, U.S. DOE open data. Any CSV with a date/time column and a consumption column at ≥ hourly resolution works.

## Machine-learning methodology
**Target:** hourly energy (kWh).  **Models:** Seasonal-naïve baseline ("same hour last week"), Linear Regression, Decision Tree,
Random Forest, Gradient Boosting (all scikit-learn).

**Features** (every one known at forecast time): hour, weekday, month, weekend flag; sine/cosine encodings of hour, weekday and month;
consumption 1, 2, 3, 24, 48 and 168 h earlier; rolling mean/std of the previous 24 h and mean of the previous 7 days.

**No data leakage**
1. Chronological split — 70 % train / 15 % validation / 15 % test, never shuffled, boundaries at midnight.
2. Features for hour *t* use only values from before *t* (a unit test proves changing the target never changes its own features).
3. Forecasts are **recursive**, exactly as in production: each midnight the model forecasts the next 168 h using only earlier data.
4. Model **selection uses validation RMSE only**; the test set is reported but never used to choose.
5. After evaluation the models are re-fitted on all data to forecast the real future.

**Metrics:** MAE, RMSE, R² and MAPE. MAPE ignores hours whose actual load is below 5 % of the mean (percentage error is undefined near zero);
the share of hours used is shown as *MAPE coverage*. Scores are reported for 1 h, 24 h and 7 days ahead.

**Prediction intervals:** empirical 90 % residual ranges per lead day from validation back-tests, shown only if there are ≥ 20 validation
forecast origins, with the **observed coverage on the test period** displayed next to them. Intervals are not shown beyond 7 days.

**Anomaly detection:** an expected value and robust spread (median / MAD over neighbouring weeks of the same weekday-hour) give a z-score;
an Isolation Forest on (z-score, log-ratio, hour-to-hour change) must agree, and the point must deviate by ≥ 25 %. Consecutive hours are merged
into events; daily totals and weekly level shifts are checked separately. Results are **statistical anomalies, never confirmed faults**.

**Recommendations:** `saving = measured energy of the targeted load × assumed reduction share × annualisation`. Assumed shares are listed
next to each result and editable in Settings. A flat tariff produces **no** peak-shifting saving claim; benchmark items are shown for context
and excluded from totals to avoid double counting.

## Model evaluation
The app computes and displays all metrics itself (**AI Energy Forecast → Model comparison**). The results below were read from that page
on the real UCI dataset (one household in Sceaux, hourly energy), for a **24-hour-ahead** forecast, evaluated on the **untouched test set**.
Values are shown as the app rounds them.

| Model (test set, 24 h ahead) | MAE (kWh) | RMSE (kWh) | R² | MAPE (%) | RMSE vs baseline |
|---|---|---|---|---|---|
| Baseline (seasonal naïve: same hour last week) | 0.56 | 0.80 | -0.301 | 78.0 | +0.0 % |
| Linear Regression | 0.44 | 0.60 | 0.261 | 62.9 | +24.6 % |
| Decision Tree | 0.50 | 0.68 | 0.073 | 77.5 | +15.6 % |
| **Random Forest** (selected) | 0.44 | 0.58 | 0.317 | 72.4 | +27.5 % |
| Gradient Boosting | 0.43 | 0.58 | 0.328 | 68.4 | +28.1 % |

How to read this honestly:
- The model is **selected on the validation set only** (lowest validation RMSE), which picked Random Forest. The test set is never used to choose.
- Random Forest and Gradient Boosting are practically tied on the test set; the small differences should not be over-interpreted.
- The best models reduce RMSE by about 27–28 % compared with the baseline, which is a real but moderate improvement.
- An R² of about 0.3 means most of the hour-to-hour variation of a single household is **not** explained: one home's consumption is
  noisy. A negative R² (the baseline) means that copying last week is worse than always predicting the average.
- These numbers belong to this dataset and this split. Other buildings or periods will give different results.

## Installation (step by step, for beginners)
You need **Python 3.10 or newer** ([python.org/downloads](https://www.python.org/downloads/) — on Windows tick *“Add Python to PATH”*).
Check with `python --version` (on macOS/Linux you may need `python3`).

1. **Get the project folder** (download the ZIP and unzip it, or `git clone`). Open a terminal *inside* the `ecocast-ai` folder
   (Windows: open the folder in File Explorer, click the address bar, type `cmd`, press Enter).
2. **Create a virtual environment** (an isolated box for this project's packages):
   ```bash
   python -m venv .venv
   ```
3. **Activate it**
   - Windows (cmd): `.venv\Scripts\activate`
   - Windows (PowerShell): `.venv\Scripts\Activate.ps1`
   - macOS / Linux: `source .venv/bin/activate`

   Your prompt now starts with `(.venv)`.
4. **Install the packages** (takes a few minutes the first time):
   ```bash
   pip install -r requirements.txt
   ```
   For the exact versions this project was tested with use `pip install -r requirements-tested.txt` instead.

## Running the application
```bash
streamlit run app.py
```
Your browser opens at <http://localhost:8501>. To stop, press `Ctrl+C` in the terminal. Next time, only activate the environment (step 3)
and run the command again — your data, buildings and models are kept in the `data/`, `database/` and `models/` folders.

## A 5-minute tour
1. **First start** — the demo dataset loads automatically (look for the yellow DEMO banner).
2. **Load real data** — sidebar → *Dataset Management* → tab *Real dataset (UCI)* → **Download from UCI and import** (≈ 20 MB, one minute).
   No internet on that machine? Download the ZIP from the UCI link elsewhere, unzip it, and upload `household_power_consumption.txt` in the same tab.
3. **Train forecasting models** — *AI Energy Forecast* → **Train models now** (30–60 s; enable *Fast training* in Settings for ~10 s).
   Explore the *Forecast*, *Actual vs predicted* and *Model comparison* tabs.
4. **Set your tariff** — *Cost & Financial* → change the price per kWh and watch every figure update; *Save as this building's tariff*.
5. **Add your own building** — *Building Management* → *Add building* (area, occupancy and tariff make cost-per-m² and benchmarks work).
6. **Upload your own CSV** — *Dataset Management* → *Upload CSV* → choose the date/time and consumption columns and the unit → **Validate, clean and import**.
7. **Get a report** — *Reports & Export* → *Monthly energy report* → **Generate** → **Download**.
8. **Check the emission factor** — *Settings → Carbon*. The default is 0.0519 kg CO₂e/kWh (French average electricity mix, 2024, ADEME Base Empreinte); change it if your buildings are on another grid.

## Running the tests
```bash
python -m pytest tests -q
```
89 tests cover preprocessing (units, duplicates, gaps, outliers, date parsing, bad input), the loader (CSV sniffing, UCI file layout, upload flow),
leakage-free feature engineering, metrics (incl. MAPE with zeros), chronological splitting, training/selection/persistence, forecasting,
cost and tariff maths, recommendation maths, anomaly detection, sustainability calculations, the database layer and PDF/CSV output.
Tests run in temporary folders and never touch your own data.

## Accounts, login and admin panel
The app has its own login system, so every user needs an account.
- **Create account / Log in / Log out.** The first account created becomes the **administrator**. Users can log in with username or email.
- **Passwords** are never stored in clear text: they are salted and hashed (PBKDF2-SHA256, 200,000 iterations). An account is locked
  for 15 minutes after 5 wrong passwords.
- **My account** lets a user change their email and password or delete their account.
- **Admin Panel** (administrators only): user list, disable/enable, unlock, make administrator, reset a password (temporary password,
  changed at the next login), and an activity log.
- **Forgot password:** an administrator resets the password in the Admin Panel (the user gets a temporary password and must
  choose a new one at the next login). An email-code reset is implemented in `accounts/mailer.py` (SMTP via `ECOCAST_SMTP_*` environment
  variables or a `[smtp]` section in `.streamlit/secrets.toml`) but it is **not shown in the login page**: it could not be verified
  on the free Streamlit hosting (the SMTP server closed the connection). **Never commit `secrets.toml`** (it is listed in `.gitignore`).
- Accounts are stored in `database/users.db`, which is also ignored by Git.

## Screenshots
| | |
|---|---|
| ![Forecast](docs/screenshots/03-ai-forecast.png) **AI Energy Forecast** | ![Financial](docs/screenshots/06-cost-financial.png) **Cost & Financial** |
| ![Recommendations](docs/screenshots/07-recommendations.png) **AI Recommendations** | ![Anomalies](docs/screenshots/09-anomaly-detection.png) **Anomaly Detection** |
| ![Sustainability](docs/screenshots/08-sustainability.png) **Sustainability** | ![Datasets](docs/screenshots/11-dataset-management.png) **Dataset Management** |

All screenshots above were taken from the deployed app running on the **real UCI dataset** (Dec 2006 – Nov 2010), with the default French tariff (EUR 0.2001/kWh) and emission factor (0.0519 kg CO₂e/kWh). Those are today's values applied to 2006–2010 consumption, so costs and emissions show what that consumption would cost or emit today, not the historical bill.

**Live demo:** https://ecocast-ai-aamir.streamlit.app — free hosting, so it may need a minute to wake up. The online copy starts empty: create an account (the first one becomes administrator), then open *Dataset Management → Real dataset (UCI) → Download*. The free server forgets accounts, downloaded data and trained models whenever the app restarts or sleeps for a long time, so after a restart it shows the synthetic demo data again and the steps above must be repeated. Run it locally to keep your data.

## Limitations and scientific honesty
- **No weather, occupancy or holiday inputs.** Forecasts learn from consumption history and the calendar only; unusual weather or events are not predicted.
- **Recursive forecasts accumulate error.** Accuracy is validated up to 7 days ahead; 30-day values are indicative trends and the app says so.
- **Costs are tariff calculations**, not utility invoices (no demand charges, taxes or fixed fees). Costs from forecasts, extrapolations or what-if tariffs are labelled *Estimated*.
- **Savings are estimates** driven by editable assumptions; they are planning figures, not guarantees. Operating hours come from per-category defaults.
- **Defaults are applied to old data.** The default tariff (EUR 0.2001/kWh, EDF Tarif Bleu base price from 1 Aug 2026, per CRE via Selectra) and emission factor (0.0519 kg CO₂e/kWh, ADEME 2024) are *today's* values applied to the 2006–2010 UCI consumption. Results show what this consumption would cost or emit today, not the real historical bill or emissions.
- **The peak/off-peak example prices and the energy-intensity benchmarks are illustrative placeholders** — use official figures for reporting.
- **Anomalies are statistical**, not diagnoses; the "possible explanation" is a hypothesis.
- The UCI data is a single household, so building-level features (area, occupancy, categories) need to be entered by you; the UCI file's *building type* is residential.
- The UCI importer is unit-tested against a file in the exact UCI layout, but the live download was not testable from the build environment (its network proxy blocked the UCI host) — if the in-app download fails on your machine, use the manual upload route described above.
- Data must be hourly or finer; daily/monthly bills are not supported yet.

## Future improvements
Weather and holiday features (e.g. Open-Meteo), probabilistic models (quantile gradient boosting), LSTM/Temporal Fusion Transformer comparison,
demand-charge tariffs, live meter connectors (MQTT / REST), multi-user login, automatic schedule detection per building,
M&V (measurement and verification) of implemented savings, and containerised deployment (Docker, Streamlit Community Cloud).

## Research and business applications
- **Facility & energy management:** budgeting, tariff selection, finding waste, prioritising audits.
- **Sustainability reporting:** transparent Scope-2 style estimates, reduction pathways.
- **Universities / hospitals / offices:** portfolio benchmarking across building categories.
- **Research:** a reproducible baseline for short-term load forecasting, leakage-safe evaluation, and anomaly-detection studies.

## Licence
The ECOCAST AI source code is released under the **MIT Licence** (see `LICENSE.txt`).
The UCI dataset is a separate work under **CC BY 4.0** and must be credited to its authors (see below).

## Acknowledgements and citation
Dataset: Hebrail, G. & Berard, A. (2012). *Individual Household Electric Power Consumption*. UCI Machine Learning Repository. https://doi.org/10.24432/C58K54 (CC BY 4.0).
