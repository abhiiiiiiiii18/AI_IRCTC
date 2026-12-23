# RailDelay AI

**Indian Railway Train Delay Prediction, PostgreSQL Data Engineering & BI Analytics**

> *Disclaimer: This is an independent, non-commercial educational and portfolio project. It is not affiliated with, endorsed by, or connected to Indian Railways or IRCTC.*

---

## Project Structure

```
RailDelay-AI/
├── app.py                   ← Streamlit dashboard & live delay predictor
├── docker-compose.yml       ← PostgreSQL 16 + Metabase BI services (reads from .env)
├── .env.example             ← Template for database credentials (copy to .env)
├── data/
│   └── raw/                 ← Raw CSV datasets (large ir_*.csv files gitignored)
├── docs/
│   ├── metabase_guide.md    ← Step-by-step Metabase dashboard guide (Linux)
│   └── powerbi_guide.md     ← Step-by-step Power BI Desktop guide (Windows / VirtualBox)
├── models/
│   └── delay_model.pkl      ← Trained LightGBM delay classifier (ROC-AUC 0.9257)
├── notebooks/
│   └── 01_eda.ipynb         ← Exploratory Data Analysis template
├── reports/figures/         ← Saved EDA & model evaluation plots
├── sql/
│   └── views.sql            ← PostgreSQL analytics views (zone, season, month, train type)
├── src/
│   ├── download_data.py     ← Kaggle dataset downloader
│   ├── data_loader.py       ← Raw CSV loader & validation helpers
│   ├── features.py          ← Feature engineering helpers
│   ├── train_model.py       ← Delay model training script
│   ├── pnr_model.py         ← PNR confirmation model training script
│   └── etl.py               ← Chunked ETL pipeline (ir_train.csv → PostgreSQL)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Streamlit app
```bash
streamlit run app.py
```

---

## Data Engineering Layer (PostgreSQL + ETL + SQL Views)

### 1. Configure database credentials (kept out of Git)
Copy `.env.example` to `.env` and set your own password (`.env` is in `.gitignore`):
```bash
cp .env.example .env
```

### 2. Start PostgreSQL (and Metabase) with Docker
```bash
# Start both PostgreSQL and Metabase (for Linux BI):
docker compose up -d

# Or start only PostgreSQL (if using Power BI Desktop in Windows / VirtualBox):
docker compose up -d postgres
```

### 3. Place the Kaggle dataset in `data/raw/`
Download and extract the `indian-railways-predict-train-delay` dataset (`ir_train.csv`, 1,500,000 rows) into `data/raw/`.

### 4. Run the ETL script
```bash
python src/etl.py
```
This reads `data/raw/ir_train.csv` in 100,000-row chunks, cleans whitespace/dates/ranges, deduplicates `journey_id`, bulk-loads the `train_journeys` table using PostgreSQL `COPY`, and creates indexes on `zone`, `season`, `(year, month)`, and `train_type`.

### 5. Create the SQL analytics views
```bash
docker exec -i rail-delay-postgres psql -U postgres -d rail_delay < sql/views.sql
```
*(Re-run this command if you re-run `src/etl.py`, since `etl.py` recreates `train_journeys` with `CASCADE`.)*

Views created in PostgreSQL:
- `vw_delay_by_zone` — Delay rate and average delay across 16 railway zones
- `vw_delay_by_season` — Delay rate, fog risk, and monsoon counts across 6 seasons
- `vw_delay_by_month` — Monthly delay trend across `2018–2024` (`month_start_date` for chronological sorting)
- `vw_delay_by_train_type` — Delay rate, average distance, and LHB coach % across 15 train types

---

## BI Dashboards (Metabase on Linux & Power BI on Windows)

You can use **either or both** BI tools against the same 4 PostgreSQL views:

- **Linux (Metabase):** Follow [docs/metabase_guide.md](docs/metabase_guide.md) to open Metabase at `http://localhost:3000`, connect to `postgres:5432` (`rail_delay`), and build the dashboard directly on the 4 SQL views.
- **Windows / VirtualBox (Power BI Desktop):** Follow [docs/powerbi_guide.md](docs/powerbi_guide.md) to connect Power BI Desktop to PostgreSQL (`localhost` on Windows or `10.0.2.2` in VirtualBox NAT) in **Import** mode, configure chronological month sorting, add weighted DAX measures, and verify your KPIs (`1,500,000` journeys, `71.89%` delay rate, `97.73 min` average delay).

---

## Tech Stack

- **Python 3.12** — ETL & ML pipeline (`pandas`, `numpy`, `scikit-learn`, `lightgbm`, `psycopg2-binary`, `python-dotenv`)
- **Streamlit & Plotly** — Interactive web app (`app.py`)
- **PostgreSQL 16 (Docker)** — Relational storage & analytical SQL views
- **Metabase (Docker) & Power BI Desktop** — Executive BI dashboards connected to PostgreSQL views
