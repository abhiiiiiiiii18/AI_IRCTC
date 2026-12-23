# Metabase Dashboard Guide (Linux) — RailDelay AI

> *Disclaimer: This is an independent, non-commercial educational and portfolio project. It is not affiliated with, endorsed by, or connected to Indian Railways or IRCTC.*

Metabase runs locally in Docker alongside PostgreSQL and connects directly to the 4 views created by [`sql/views.sql`](../sql/views.sql).

---

## 1. Start PostgreSQL & Metabase

From the project root:

```bash
docker compose up -d
```

- PostgreSQL runs on `localhost:5432` (and `postgres:5432` inside Docker).
- Metabase runs at **http://localhost:3000** (first startup takes ~30–60 seconds).

---

## 2. First-Time Metabase Setup & Database Connection

1. Open **http://localhost:3000** in your browser and click **Let's get started**.
2. Create your local admin account (stored locally in the `metabase_data` Docker volume).
3. On **Add your data**, choose **PostgreSQL** and enter:
   - **Display name:** `RailDelay AI`
   - **Host:** `postgres` *(use `postgres`, not `localhost`, because Metabase connects over the Docker Compose network)*
   - **Port:** `5432`
   - **Database name:** `rail_delay` *(matching `DB_NAME` in `.env`)*
   - **Username:** `postgres` *(matching `DB_USER` in `.env`)*
   - **Password:** your `DB_PASSWORD` from `.env`
4. Click **Connect database → Finish**.
5. Under **Browse → Databases → RailDelay AI → public**, you will see `train_journeys` and the 4 views (`vw_delay_by_zone`, `vw_delay_by_season`, `vw_delay_by_month`, `vw_delay_by_train_type`).

---

## 3. Build the Dashboard (Using the SQL Editor)

For each card below, click **`+ New` (top-right) → `SQL query`**, paste the query, click **`▶`** (or `Ctrl + Enter`), pick **Visualization** (bottom-left), click **Save**, and choose **Yes please!** when asked to add it to your dashboard (**`RailDelay AI — Train Delay Analytics`**):

### KPI Number Cards (Visualization: **Number**)
1. **Total Journeys** *(Expected: `1,500,000`)*
   ```sql
   SELECT SUM(total_journeys) AS total_journeys
   FROM vw_delay_by_month;
   ```
2. **Overall Delay Rate %** *(Expected: `71.89`)*
   ```sql
   SELECT ROUND(100.0 * SUM(delayed_journeys) / SUM(total_journeys), 2) AS delay_rate_pct
   FROM vw_delay_by_month;
   ```
3. **Overall Avg Delay (min)** *(Expected: `97.73`)*
   ```sql
   SELECT ROUND(SUM(total_delay_minutes)::numeric / SUM(total_journeys), 2) AS avg_delay_minutes
   FROM vw_delay_by_month;
   ```

### 4 Core Charts
1. **Delays by Railway Zone** → Visualization: **Row** *(top: `Eastern Railway (ER)` at `89.32%`)*
   ```sql
   SELECT zone, delay_rate_pct, avg_delay_minutes
   FROM vw_delay_by_zone
   ORDER BY delay_rate_pct DESC;
   ```
2. **Delays by Season** → Visualization: **Bar** *(top: `Monsoon` at `92.82%`)*
   ```sql
   SELECT season, delay_rate_pct, avg_delay_minutes
   FROM vw_delay_by_season
   ORDER BY delay_rate_pct DESC;
   ```
3. **Monthly Delay Rate Trend** → Visualization: **Line** *(X: `month_start_date`, Y: `delay_rate_pct`)*
   ```sql
   SELECT month_start_date, delay_rate_pct, avg_delay_minutes
   FROM vw_delay_by_month
   ORDER BY month_start_date;
   ```
4. **Delays by Train Type** → Visualization: **Row** *(top: `Passenger Train` at `88.04%`, lowest: `Vande Bharat Express` at `44.34%`)*
   ```sql
   SELECT train_type, delay_rate_pct, avg_delay_minutes
   FROM vw_delay_by_train_type
   ORDER BY delay_rate_pct DESC;
   ```
