-- SQL Analytics Views for RailDelay AI (built strictly on real columns in train_journeys)

-- 1. Delays by Railway Zone
CREATE OR REPLACE VIEW vw_delay_by_zone AS
SELECT
    zone,
    zone_abbr,
    COUNT(*) AS total_journeys,
    SUM(is_delayed) AS delayed_journeys,
    COUNT(*) - SUM(is_delayed) AS on_time_journeys,
    ROUND(100.0 * SUM(is_delayed) / COUNT(*), 2) AS delay_rate_pct,
    ROUND(AVG(delay_minutes), 2) AS avg_delay_minutes,
    ROUND(AVG(CASE WHEN is_delayed = 1 THEN delay_minutes END), 2) AS avg_delay_when_late_minutes,
    ROUND(AVG(zone_congestion_index), 3) AS avg_congestion_index
FROM train_journeys
GROUP BY zone, zone_abbr
ORDER BY delay_rate_pct DESC;

-- 2. Delays by Season
CREATE OR REPLACE VIEW vw_delay_by_season AS
SELECT
    season,
    COUNT(*) AS total_journeys,
    SUM(is_delayed) AS delayed_journeys,
    COUNT(*) - SUM(is_delayed) AS on_time_journeys,
    ROUND(100.0 * SUM(is_delayed) / COUNT(*), 2) AS delay_rate_pct,
    ROUND(AVG(delay_minutes), 2) AS avg_delay_minutes,
    ROUND(AVG(CASE WHEN is_delayed = 1 THEN delay_minutes END), 2) AS avg_delay_when_late_minutes,
    SUM(is_fog_risk) AS fog_risk_journeys,
    SUM(is_monsoon_season) AS monsoon_journeys
FROM train_journeys
GROUP BY season
ORDER BY delay_rate_pct DESC;

-- 3. Delays by Year and Month
CREATE OR REPLACE VIEW vw_delay_by_month AS
SELECT
    year,
    month,
    TO_CHAR(MAKE_DATE(year, month, 1), 'Mon') AS month_name,
    MAKE_DATE(year, month, 1) AS month_start_date,
    COUNT(*) AS total_journeys,
    SUM(is_delayed) AS delayed_journeys,
    SUM(delay_minutes) AS total_delay_minutes,
    ROUND(100.0 * SUM(is_delayed) / COUNT(*), 2) AS delay_rate_pct,
    ROUND(AVG(delay_minutes), 2) AS avg_delay_minutes
FROM train_journeys
GROUP BY year, month
ORDER BY year, month;

-- 4. Delays by Train Type
CREATE OR REPLACE VIEW vw_delay_by_train_type AS
SELECT
    train_type,
    COUNT(*) AS total_journeys,
    SUM(is_delayed) AS delayed_journeys,
    COUNT(*) - SUM(is_delayed) AS on_time_journeys,
    ROUND(100.0 * SUM(is_delayed) / COUNT(*), 2) AS delay_rate_pct,
    ROUND(AVG(delay_minutes), 2) AS avg_delay_minutes,
    ROUND(AVG(CASE WHEN is_delayed = 1 THEN delay_minutes END), 2) AS avg_delay_when_late_minutes,
    ROUND(AVG(distance_km), 1) AS avg_distance_km,
    ROUND(100.0 * AVG(has_lhb_coaches), 2) AS lhb_coach_pct
FROM train_journeys
GROUP BY train_type
ORDER BY delay_rate_pct DESC;
