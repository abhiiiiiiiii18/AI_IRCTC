# Power BI Dashboard Guide — RailDelay AI

> *Disclaimer: This is an independent, non-commercial educational and portfolio project. It is not affiliated with, endorsed by, or connected to Indian Railways or IRCTC.*

This guide walks you through building a Power BI Desktop dashboard (on Windows or a Windows Virtual PC) connected to the 4 PostgreSQL views created by [`sql/views.sql`](../sql/views.sql).

---

## 1. Prerequisites

1. **PostgreSQL is running and loaded:**
   - On this Linux host, `rail-delay-postgres` runs in Docker on port `5432`:
     ```bash
     docker compose up -d
     ```
   - Confirm the 4 views exist (`vw_delay_by_zone`, `vw_delay_by_season`, `vw_delay_by_month`, `vw_delay_by_train_type`), built from the `1,500,000` rows in `train_journeys` (`2018-01-01` to `2024-12-30`).
2. **Power BI Desktop** installed in your Windows PC / Windows Virtual PC.
   - If Power BI prompts for a PostgreSQL driver (*Npgsql*), follow the link in the prompt to install Npgsql and restart Power BI Desktop.

---

## 2. Connect Power BI to PostgreSQL

1. Open **Power BI Desktop**.
2. Click **Get Data → More… → Database → PostgreSQL database → Connect**.
3. Enter the connection details:
   - **Server:**
     - If PostgreSQL runs on the **same Windows machine**: `localhost`
     - If Power BI is inside a **Windows Virtual PC on your Linux host** (so you don't need to reload data inside the VM): use your Linux host IP on port `5432` (for example `10.0.2.2` in VirtualBox NAT, `192.168.122.1` in QEMU/KVM, or your Linux machine's LAN IP from `hostname -I`).
   - **Database:** `rail_delay`
   - **Data Connectivity mode:** **Import** *(recommended — the 4 views are already pre-aggregated to 16, 6, 84, and 15 rows, so Import refreshes in under a second)*.
4. On the credentials screen, choose **Database**, enter:
   - **User name:** `postgres` *(or `DB_USER` from `.env`)*
   - **Password:** your `DB_PASSWORD` from `.env`
   and click **Connect**.
   - If prompted about an unencrypted connection, click **OK** to continue.
5. In the **Navigator** window, check only the **4 views**:
   - `vw_delay_by_zone`
   - `vw_delay_by_season`
   - `vw_delay_by_month`
   - `vw_delay_by_train_type`
6. Click **Load**.

---

## 3. Clean Up Column Types & Sort Order

Switch to **Table view** (left sidebar) and check `vw_delay_by_month`:

1. Click **`month_start_date`** → in **Column tools**, confirm **Data type** is **Date**.
2. Click **`month_name`** → in **Column tools → Sort by column**, select **`month`**.
   - *Why:* Without this, Power BI sorts month names alphabetically (`Apr`, `Aug`, `Dec`, ...) instead of `Jan` → `Dec`.

---

## 4. Create DAX Measures (Exact Totals & Rates)

In **Report view**, right-click **`vw_delay_by_month` → New measure** and add these 4 measures:

```dax
Total Journeys = SUM(vw_delay_by_month[total_journeys])
```

```dax
Delayed Journeys = SUM(vw_delay_by_month[delayed_journeys])
```

```dax
Delay Rate % = DIVIDE([Delayed Journeys], [Total Journeys], 0)
```
*(Format as **Percentage** with 2 decimal places.)*

```dax
Avg Delay (min) = DIVIDE(SUM(vw_delay_by_month[total_delay_minutes]), [Total Journeys], 0)
```
*(Format as **Decimal number** with 2 decimal places.)*

---

## 5. Build the Dashboard Page

Create one **Executive Overview** page with:

### A. Slicer (Top Bar)
- **Visual:** Slicer → **Field:** `vw_delay_by_month[year]` (Style: **Tile** or **Dropdown**).
- *Note:* `vw_delay_by_zone`, `vw_delay_by_season`, and `vw_delay_by_train_type` are pre-aggregated across all years (`2018–2024`), so this `year` slicer filters the **KPI cards** and **Monthly Trend** chart.

### B. KPI Cards (Top Row — 4 Cards)
Add 4 **Card** visuals using the DAX measures:
1. **`Total Journeys`** → `1,500,000`
2. **`Delayed Journeys`** → `1,078,329`
3. **`Delay Rate %`** → `71.89%`
4. **`Avg Delay (min)`** → `97.73`

### C. 4 Charts
1. **Monthly Delay Rate Trend (Line Chart)** — `vw_delay_by_month`
   - **X-axis:** `month_start_date` *(choose the date field itself rather than Date Hierarchy)* | **Y-axis:** `[Delay Rate %]`
   - **Tooltips:** `[Avg Delay (min)]`, `[Total Journeys]`, `[Delayed Journeys]`
2. **Delays by Railway Zone (Clustered Bar Chart)** — `vw_delay_by_zone`
   - **Y-axis:** `zone` | **X-axis:** `delay_rate_pct` (turn on **Data labels**, sort descending)
   - **Tooltips:** `avg_delay_minutes`, `avg_delay_when_late_minutes`, `avg_congestion_index`, `total_journeys`
3. **Delays by Season (Clustered Column Chart)** — `vw_delay_by_season`
   - **X-axis:** `season` | **Y-axis:** `delay_rate_pct` (sort descending, turn on **Data labels**)
   - **Tooltips:** `avg_delay_minutes`, `avg_delay_when_late_minutes`, `fog_risk_journeys`, `monsoon_journeys`
4. **Delays by Train Type (Clustered Bar Chart)** — `vw_delay_by_train_type`
   - **Y-axis:** `train_type` | **X-axis:** `delay_rate_pct` (sort descending, turn on **Data labels**)
   - **Tooltips:** `avg_delay_minutes`, `avg_delay_when_late_minutes`, `avg_distance_km`, `lhb_coach_pct`

---

## 6. Verify Your Numbers

With no filters selected, your dashboard should match the PostgreSQL views exactly:

| Check | Expected Value |
|---|---|
| Total Journeys | `1,500,000` |
| Delayed Journeys (>15 min) | `1,078,329` (`71.89%`) |
| Overall Avg Delay | `97.73 min` |
| Highest-Delay Zone | `Eastern Railway (ER)` — `89.32%` (`120.52 min` avg) |
| Lowest-Delay Zone | `South Western Railway (SWR)` — `50.22%` (`70.30 min` avg) |
| Highest-Delay Season | `Monsoon` — `92.82%` (`126.68 min` avg) |
| Lowest-Delay Season | `Summer` — `48.56%` (`65.11 min` avg) |
| Highest-Delay Train Type | `Passenger Train` — `88.04%` (`130.53 min` avg) |
| Lowest-Delay Train Type | `Vande Bharat Express` — `44.34%` (`50.98 min` avg) |
