"""
app.py — AI IRCTC Streamlit Dashboard
Run with: venv/Scripts/streamlit.exe run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import os
import re
import warnings
warnings.filterwarnings("ignore")

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI IRCTC — Train Delay Predictor",
    page_icon="🚆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"] { background: #1a1d27; }
h1 { color: #4fc3f7 !important; }
h2 { color: #81d4fa !important; }
h3 { color: #b3e5fc !important; }
.metric-card {
    background: linear-gradient(135deg, #1e2130, #252a3a);
    border: 1px solid #2d3452;
    border-radius: 12px;
    padding: 18px;
    text-align: center;
    margin: 6px 0;
}
.metric-card .value { font-size: 2rem; font-weight: 700; color: #4fc3f7; }
.metric-card .label { font-size: 0.85rem; color: #8892b0; margin-top: 4px; }
.highlight { color: #f39c12; font-weight: bold; }
.good { color: #2ecc71; font-weight: bold; }
.bad  { color: #e74c3c; font-weight: bold; }
</style>
""", unsafe_allow_html=True)

# ─── Load data ────────────────────────────────────────────────────────────────
@st.cache_data
def load_etrain():
    return pd.read_csv("data/raw/etrain_delays.csv")

@st.cache_data
def load_small():
    df = pd.read_csv("data/raw/indian_railway_delay_data_.csv")
    df["delay_minutes"] = (
        pd.to_timedelta(df["Dealy_min"].astype(str), errors="coerce")
        .dt.total_seconds() / 60
    )
    return df

@st.cache_data
def load_trains():
    return pd.read_csv("data/raw/trains_cleartrip.csv")

@st.cache_resource
def load_model():
    path = "models/delay_model.pkl"
    if os.path.exists(path):
        return joblib.load(path)
    return None

df        = load_etrain()
df_small  = load_small()
df_trains = load_trains()
model_pkg = load_model()

# ─── Pre-build route lookup for O(1) station search ───────────────────────────
@st.cache_data
def build_route_index(df_trains_raw: pd.DataFrame, df_etrain_raw: pd.DataFrame):
    """
    Returns:
      all_stations   — sorted list of unique station names (title-case)
      delay_lookup   — dict { normalised_train_name -> avg_delay_minutes }
      reliability_lk — dict { normalised_train_name -> pct_right_time }
      sig_delay_lk   — dict { normalised_train_name -> pct_significant_delay }
    """
    def _norm(s: str) -> str:
        """Lower-case, strip punctuation, collapse spaces."""
        return re.sub(r'[^a-z0-9 ]', '', str(s).lower()).strip()

    # Build delay aggregates per train (over all stations)
    agg = (
        df_etrain_raw
        .groupby("train_name")
        .agg(
            avg_delay=("average_delay_minutes", "mean"),
            pct_ontime=("pct_right_time", "mean"),
            pct_sig=("pct_significant_delay", "mean"),
        )
        .reset_index()
    )
    delay_lookup   = {_norm(r["train_name"]): float(r["avg_delay"])   for _, r in agg.iterrows()}
    reliability_lk = {_norm(r["train_name"]): float(r["pct_ontime"]) for _, r in agg.iterrows()}
    sig_delay_lk   = {_norm(r["train_name"]): float(r["pct_sig"])    for _, r in agg.iterrows()}

    # All unique station city names from cleartrip
    starts = df_trains_raw["Starts"].dropna().unique().tolist()
    ends   = df_trains_raw["Ends"].dropna().unique().tolist()
    all_stations = sorted(set(starts + ends))

    return all_stations, delay_lookup, reliability_lk, sig_delay_lk

all_stations, delay_lookup, reliability_lk, sig_delay_lk = build_route_index(df_trains, df)

def _norm(s: str) -> str:
    return re.sub(r'[^a-z0-9 ]', '', str(s).lower()).strip()

def _score_train(train_name: str) -> dict:
    """Return reliability score (0-100, higher = better) and delay info."""
    key = _norm(train_name)
    # Exact match first, then partial match
    delay = delay_lookup.get(key)
    ontime = reliability_lk.get(key)
    sig = sig_delay_lk.get(key)

    if delay is None:
        # Try fuzzy: find best matching key by common words
        words = set(key.split())
        best_score = 0
        best_key = None
        for k in delay_lookup:
            kwords = set(k.split())
            score = len(words & kwords) / max(len(words | kwords), 1)
            if score > best_score:
                best_score = score
                best_key = k
        if best_key and best_score > 0.3:
            delay  = delay_lookup[best_key]
            ontime = reliability_lk[best_key]
            sig    = sig_delay_lk[best_key]
        else:
            # Use overall dataset averages as fallback
            delay, ontime, sig = 15.0, 65.0, 20.0

    # Composite reliability score (0-100): weighted mix of on-time % and inverse sig-delay
    reliability_score = max(0.0, min(100.0, ontime * 0.7 + (100 - sig) * 0.3))
    return {
        "avg_delay_min":     round(delay, 1),
        "pct_ontime":        round(ontime, 1),
        "pct_sig_delay":     round(sig, 1),
        "reliability_score": round(reliability_score, 1),
    }

def _day_filter_label(day_name: str) -> str:
    """Map weekday name to IRCTC run-day hint (illustrative — no timetable day data)."""
    # cleartrip data doesn't include running days, so we add a note only
    return day_name

SEASON_TIPS = {
    "Winter":       "❄️ Fog alerts: North India trains often delayed Dec-Feb. Pick trains starting south of Delhi.",
    "Summer":       "☀️ Summer vacations (May-Jun) cause heavy rush. Rajdhani/Shatabdi more reliable.",
    "Monsoon":      "🌧️ Monsoon disruptions peak Jul-Sep on coastal & North-East routes.",
    "Post-Monsoon": "🍂 Best season for travel — lowest delay rates historically.",
}

# ─── Sidebar navigation ───────────────────────────────────────────────────────
st.sidebar.markdown("## 🚆 AI IRCTC")
st.sidebar.markdown("*Train Delay Intelligence Platform*")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["🏠 Overview", "📊 EDA", "🤖 Model Results", "🔮 Predict Delay", "🗺️ Route Planner"],
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Dataset Stats**")
st.sidebar.metric("Train-Station Combos", f"{len(df):,}")
st.sidebar.metric("Unique Trains", f"{df['train_name'].nunique():,}")
st.sidebar.metric("Unique Stations", f"{df['station_name'].nunique():,}")
st.sidebar.markdown("---")
st.sidebar.caption("© 2026 AI IRCTC | abhinischal18")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("🚆 AI IRCTC — Train Delay Intelligence")
    st.markdown("*Predicting Indian Railway delays with Machine Learning*")
    st.markdown("---")

    # KPI cards
    col1, col2, col3, col4 = st.columns(4)
    avg_delay   = df["average_delay_minutes"].mean()
    median_delay = df["average_delay_minutes"].median()
    ontime_pct  = df["pct_right_time"].mean()
    sig_pct     = df["pct_significant_delay"].mean()

    for col, val, label, fmt in zip(
        [col1, col2, col3, col4],
        [avg_delay, median_delay, ontime_pct, sig_pct],
        ["Avg Delay", "Median Delay", "On-Time Rate", "Significantly Late"],
        ["{:.1f} min", "{:.1f} min", "{:.1f}%", "{:.1f}%"],
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="value">{fmt.format(val)}</div>
            <div class="label">{label}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    col_a, col_b = st.columns(2)

    # Punctuality breakdown donut
    with col_a:
        st.subheader("📌 Punctuality Breakdown")
        labels = ["On Time", "Slight Delay", "Significant Delay", "Cancelled/Unknown"]
        values = [
            df["pct_right_time"].mean(),
            df["pct_slight_delay"].mean(),
            df["pct_significant_delay"].mean(),
            df["pct_cancelled_unknown"].mean(),
        ]
        colors = ["#2ecc71", "#f39c12", "#e74c3c", "#95a5a6"]
        fig = go.Figure(go.Pie(
            labels=labels, values=values, hole=0.5,
            marker=dict(colors=colors),
            textinfo="label+percent"
        ))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"), showlegend=False, height=350,
            margin=dict(t=10, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

    # Delay distribution histogram
    with col_b:
        st.subheader("📉 Average Delay Distribution")
        data = df["average_delay_minutes"].dropna()
        fig = px.histogram(data, nbins=60, color_discrete_sequence=["#4fc3f7"])
        fig.add_vline(x=data.median(), line_dash="dash", line_color="#f39c12",
                      annotation_text=f"Median: {data.median():.0f} min",
                      annotation_font_color="#f39c12")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"), height=350,
            xaxis_title="Avg Delay (minutes)", yaxis_title="Count",
            margin=dict(t=10, b=40)
        )
        st.plotly_chart(fig, use_container_width=True)

    # Dataset table snapshot
    st.markdown("---")
    st.subheader("🗃️ Datasets Loaded")
    st.markdown("""
    | Dataset | Rows | Description |
    |---|---|---|
    | `etrain_delays.csv` | 1,900 | Station-level delay stats from ETrain.info |
    | `indian_railway_delay_data_.csv` | 100 | Scheduled vs actual times with seasons |
    | `trains_cleartrip.csv` | 3,754 | IRCTC train route timetables |
    """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs([
        "🏆 Most Delayed Trains", "🚉 Station Analysis",
        "🗓️ Seasonal Patterns", "🔗 Correlations"
    ])

    # Tab 1 — Most delayed trains
    with tab1:
        st.subheader("Top Most Delayed Trains")
        n = st.slider("Show top N trains", 5, 30, 15)
        train_agg = (
            df.groupby("train_name")
            .agg(avg_delay=("average_delay_minutes","mean"),
                 pct_ontime=("pct_right_time","mean"),
                 pct_sig=("pct_significant_delay","mean"),
                 stations=("station_name","count"))
            .reset_index()
            .sort_values("avg_delay", ascending=False)
            .head(n)
        )
        fig = px.bar(
            train_agg[::-1], x="avg_delay", y="train_name", orientation="h",
            color="avg_delay", color_continuous_scale="Reds",
            labels={"avg_delay": "Avg Delay (min)", "train_name": "Train"},
            text=train_agg[::-1]["avg_delay"].apply(lambda x: f"{x:.0f} min"),
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"), height=max(400, n*30),
            coloraxis_showscale=False, margin=dict(l=200, r=80)
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("View full table"):
            st.dataframe(train_agg.reset_index(drop=True), use_container_width=True)

    # Tab 2 — Station analysis
    with tab2:
        st.subheader("Station-Level Delay Analysis")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Top 10 Worst Stations (by avg delay)**")
            worst = df.nlargest(10, "average_delay_minutes")[["station_name","train_name","average_delay_minutes"]]
            st.dataframe(worst.reset_index(drop=True), use_container_width=True)
        with col2:
            st.markdown("**Top 10 Best Stations (lowest avg delay)**")
            best = df[df["average_delay_minutes"].notna()].nsmallest(10, "average_delay_minutes")[["station_name","train_name","average_delay_minutes"]]
            st.dataframe(best.reset_index(drop=True), use_container_width=True)

        st.markdown("---")
        search = st.text_input("🔍 Search station or train name")
        if search:
            filtered = df[df["station_name"].str.contains(search, case=False, na=False) |
                          df["train_name"].str.contains(search, case=False, na=False)]
            st.dataframe(filtered[["train_name","station_name","average_delay_minutes","pct_right_time","pct_significant_delay"]].reset_index(drop=True), use_container_width=True)

    # Tab 3 — Seasonal patterns
    with tab3:
        st.subheader("Seasonal Delay Patterns")
        sea = df_small.groupby("Season")["delay_minutes"].agg(["mean","median","count"]).reset_index()
        sea.columns = ["Season","Avg Delay","Median Delay","Count"]
        fig = px.bar(sea, x="Season", y="Avg Delay", color="Avg Delay",
                     color_continuous_scale="YlOrRd", text="Avg Delay")
        fig.update_traces(texttemplate="%{text:.1f} min", textposition="outside")
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="white"), height=400, coloraxis_showscale=False,
            yaxis_title="Avg Delay (minutes)"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Source dataset (100 rows — scheduled vs actual times)**")
        st.dataframe(df_small[["Train_name","Source","Destitnation","Season","Dealy_min","delay_minutes"]].head(20), use_container_width=True)

    # Tab 4 — Correlations
    with tab4:
        st.subheader("Feature Correlations")
        num_cols = ["average_delay_minutes","pct_right_time","pct_slight_delay","pct_significant_delay","pct_cancelled_unknown"]
        corr = df[num_cols].corr()
        fig = px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                        text_auto=".2f", aspect="auto",
                        labels=dict(x="Feature", y="Feature", color="Correlation"))
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"), height=450
        )
        st.plotly_chart(fig, use_container_width=True)
        st.info("💡 **Key insight**: `avg_delay` correlates strongly with `pct_significant_delay` (r=**0.84**) — trains that often run very late also accumulate the highest average delays.")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL RESULTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Results":
    st.title("🤖 Model Training Results")
    st.markdown("---")

    # Results table
    results = {
        "Model":    ["LightGBM 🏆", "XGBoost", "Random Forest"],
        "Accuracy": [0.9816,         0.9789,     0.9789],
        "ROC-AUC":  [0.9995,         0.9983,     0.9956],
        "F1 Score": [0.9815,         0.9789,     0.9789],
    }
    df_results = pd.DataFrame(results)

    col1, col2, col3 = st.columns(3)
    for col, metric, val, color in zip(
        [col1, col2, col3],
        ["Best Accuracy", "Best ROC-AUC", "Best F1"],
        ["98.16%", "0.9995", "0.9815"],
        ["#2ecc71", "#4fc3f7", "#f39c12"]
    ):
        col.markdown(f"""
        <div class="metric-card">
            <div class="value" style="color:{color}">{val}</div>
            <div class="label">{metric} (LightGBM)</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.subheader("📊 Model Comparison")

    # Grouped bar chart
    fig = go.Figure()
    colors = {"Accuracy": "#4fc3f7", "ROC-AUC": "#2ecc71", "F1 Score": "#f39c12"}
    for metric, color in colors.items():
        fig.add_trace(go.Bar(
            name=metric, x=df_results["Model"], y=df_results[metric],
            marker_color=color, text=df_results[metric].apply(lambda x: f"{x:.4f}"),
            textposition="outside"
        ))
    fig.update_layout(
        barmode="group", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"), height=450, yaxis=dict(range=[0.95, 1.01]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        title="All Models Beat the IRCTC Baseline (67.1% Acc / 0.75 AUC) by a Wide Margin"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.subheader("📋 Full Results Table")
    st.dataframe(df_results.set_index("Model"), use_container_width=True)

    st.markdown("---")
    st.subheader("🎯 Target Definition")
    st.info("""
    **`is_delayed = 1`** when `pct_significant_delay > 10%`  
    (i.e., more than 10% of journeys at that station are significantly late)  
    
    **Class Balance**: 38.8% delayed · 61.2% on-time  
    **Train/Test Split**: 80% / 20% (stratified)
    """)

    if model_pkg:
        st.success("✅ Model file loaded from `models/delay_model.pkl`")
        st.markdown(f"**Features used**: `{', '.join(model_pkg['features'])}`")
    else:
        st.warning("⚠️ Model file not found — run `venv/Scripts/python.exe src/train_model.py` to train")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — LIVE PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Predict Delay":
    st.title("🔮 Live Delay Prediction")
    st.markdown("*Use our trained LightGBM model to predict if a train-station combination will be significantly delayed.*")
    st.markdown("---")

    if model_pkg is None:
        st.error("❌ No trained model found. Please run training first.")
        st.stop()

    model = model_pkg["model"]
    le_train   = model_pkg.get("le_train")
    le_station = model_pkg.get("le_station")

    col1, col2 = st.columns([1, 1])

    # ── Build name→code lookup for stations ───────────────────────────────────
    station_name_to_code = df.drop_duplicates("station_name").set_index("station_name")["station_code"].to_dict()

    with col1:
        st.subheader("📝 Input Parameters")

        all_trains   = sorted(df["train_name"].unique())
        all_stations = sorted(df["station_name"].unique())

        selected_train   = st.selectbox("🚂 Select Train", all_trains)
        selected_station = st.selectbox("🚉 Select Station", all_stations)

        # Auto-fill from real data if combo exists
        mask_combo = (df["train_name"] == selected_train) & (df["station_name"] == selected_station)
        hist = df[mask_combo]

        if not hist.empty:
            default_ontime    = float(hist["pct_right_time"].values[0])
            default_slight    = float(hist["pct_slight_delay"].values[0])
            default_cancelled = float(hist["pct_cancelled_unknown"].values[0])
            st.success(f"✅ Historical data found — sliders auto-filled from real stats")
        else:
            default_ontime, default_slight, default_cancelled = 50.0, 15.0, 5.0
            st.caption("No exact match for this combo — adjust sliders manually")

        st.markdown("**Historical delay percentages:**")
        pct_ontime    = st.slider("On-Time % (historical)", 0.0, 100.0, default_ontime, 0.5)
        pct_slight    = st.slider("Slight Delay %",         0.0, 60.0,  default_slight, 0.5)
        pct_cancelled = st.slider("Cancelled/Unknown %",    0.0, 50.0,  default_cancelled, 0.5)

    with col2:
        st.subheader("🎯 Prediction")

        if st.button("🔮 Predict Now", use_container_width=True, type="primary"):
            # Encode train name
            try:
                train_enc = le_train.transform([selected_train])[0]
            except Exception:
                train_enc = 0

            # Encode station using CODE (not name) — fixes the mismatch bug
            station_code = station_name_to_code.get(selected_station, selected_station)
            try:
                station_enc = le_station.transform([station_code])[0]
            except Exception:
                station_enc = 0

            X_input = pd.DataFrame([{
                "train_name_enc":     train_enc,
                "station_code_enc":   station_enc,
                "pct_right_time":     pct_ontime,
                "pct_slight_delay":   pct_slight,
                "pct_cancelled_unknown": pct_cancelled,
            }])

            prob = model.predict_proba(X_input)[0][1]
            pred = int(prob >= 0.5)

            # Show result
            if pred == 1:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#c0392b,#922b21);border-radius:16px;padding:30px;text-align:center;">
                    <div style="font-size:3rem">⚠️</div>
                    <div style="font-size:1.8rem;font-weight:700;color:white">LIKELY DELAYED</div>
                    <div style="font-size:1.2rem;color:#f8c4c4;margin-top:8px">Confidence: {prob*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#1e8449,#196f3d);border-radius:16px;padding:30px;text-align:center;">
                    <div style="font-size:3rem">✅</div>
                    <div style="font-size:1.8rem;font-weight:700;color:white">LIKELY ON TIME</div>
                    <div style="font-size:1.2rem;color:#abebc6;margin-top:8px">Confidence: {(1-prob)*100:.1f}%</div>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<br>", unsafe_allow_html=True)

            # Probability gauge
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                title={"text": "Delay Probability (%)", "font": {"color": "white"}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "white"},
                    "bar": {"color": "#e74c3c" if prob > 0.5 else "#2ecc71"},
                    "steps": [
                        {"range": [0, 30],  "color": "#1a3a2a"},
                        {"range": [30, 60], "color": "#3a3010"},
                        {"range": [60, 100],"color": "#3a1010"},
                    ],
                    "threshold": {"line": {"color": "white", "width": 3}, "value": 50}
                },
                number={"suffix": "%", "font": {"color": "white", "size": 36}}
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font=dict(color="white"), height=280,
                margin=dict(t=30, b=0)
            )
            st.plotly_chart(fig, use_container_width=True)

            # Show station historical stats
            mask = (df["train_name"] == selected_train) & (df["station_name"] == selected_station)
            hist = df[mask]
            if not hist.empty:
                st.info(f"""
                **Historical stats for {selected_train} @ {selected_station}:**  
                Avg Delay: **{hist['average_delay_minutes'].values[0]:.1f} min** ·  
                On-Time: **{hist['pct_right_time'].values[0]:.1f}%** ·  
                Sig. Delay: **{hist['pct_significant_delay'].values[0]:.1f}%**
                """)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — SMART ROUTE PLANNER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🗺️ Route Planner":

    # ── Extra CSS just for this page ─────────────────────────────────────────
    st.markdown("""
    <style>
    .route-card {
        background: linear-gradient(135deg, #1a1d2e, #222640);
        border: 1px solid #2d3452;
        border-radius: 14px;
        padding: 20px 24px;
        margin: 10px 0;
        transition: border 0.2s;
    }
    .route-card:hover { border-color: #4fc3f7; }
    .rank-badge {
        display:inline-block;
        background:#4fc3f7;
        color:#0f1117;
        font-weight:700;
        border-radius:50%;
        width:30px;height:30px;
        line-height:30px;
        text-align:center;
        font-size:0.95rem;
        margin-right:10px;
    }
    .reliability-high { color: #2ecc71; font-weight:700; }
    .reliability-mid  { color: #f39c12; font-weight:700; }
    .reliability-low  { color: #e74c3c; font-weight:700; }
    .train-name { font-size:1.15rem; font-weight:700; color:#e0e6f0; }
    .train-meta { font-size:0.85rem; color:#8892b0; margin-top:4px; }
    .tip-box {
        background: linear-gradient(135deg, #1a2640, #1a2030);
        border-left: 4px solid #4fc3f7;
        border-radius: 8px;
        padding: 14px 18px;
        margin-top: 12px;
        font-size: 0.95rem;
        color: #cdd6f4;
    }
    </style>
    """, unsafe_allow_html=True)

    st.title("🗺️ Smart Route Planner")
    st.markdown("*Find the most reliable trains between any two stations — ranked by least delay risk.*")
    st.markdown("---")

    # ── Input panel ──────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns([2, 2, 1])

    with c1:
        src = st.selectbox(
            "🚉 Boarding Station",
            options=all_stations,
            index=all_stations.index("New Delhi") if "New Delhi" in all_stations else 0,
            help="Type to search your boarding city"
        )
    with c2:
        # Exclude source from destination list
        dest_options = [s for s in all_stations if s != src]
        dest_default = "Mumbai Central" if "Mumbai Central" in dest_options else dest_options[0]
        dest = st.selectbox(
            "🏁 Destination Station",
            options=dest_options,
            index=dest_options.index(dest_default) if dest_default in dest_options else 0,
            help="Type to search your destination city"
        )
    with c3:
        travel_date = st.date_input("📅 Travel Date", value=pd.Timestamp.today())

    search_btn = st.button("🔍 Find Best Trains", type="primary", use_container_width=True)

    st.markdown("---")

    if search_btn or True:   # show results reactively on any input change
        if src == dest:
            st.warning("⚠️ Boarding and destination stations cannot be the same.")
            st.stop()

        # ── Query: trains from src → dest (direct) ───────────────────────────
        direct_mask = (
            (df_trains["Starts"].str.lower() == src.lower()) &
            (df_trains["Ends"].str.lower() == dest.lower())
        )
        direct_trains = df_trains[direct_mask].copy()

        # ── Also find trains starting at src (partial routes) ────────────────
        from_src = df_trains[df_trains["Starts"].str.lower() == src.lower()].copy()
        to_dest  = df_trains[df_trains["Ends"].str.lower() == dest.lower()].copy()

        # ── Compute date-based context ────────────────────────────────────────
        travel_month = travel_date.month
        travel_dow   = travel_date.strftime("%A")   # e.g. "Monday"
        if travel_month in [12, 1, 2]:
            season = "Winter"
        elif travel_month in [3, 4, 5]:
            season = "Summer"
        elif travel_month in [6, 7, 8, 9]:
            season = "Monsoon"
        else:
            season = "Post-Monsoon"

        # ── Score and rank each DIRECT train only (src → dest) ───────────────
        scored_rows = []
        for _, row in direct_trains.iterrows():
            sc = _score_train(row["Train name"])
            scored_rows.append({
                "train_no":          row["Train no."],
                "train_name":        row["Train name"],
                "from":              row["Starts"],
                "to":                row["Ends"],
                "avg_delay_min":     sc["avg_delay_min"],
                "pct_ontime":        sc["pct_ontime"],
                "pct_sig_delay":     sc["pct_sig_delay"],
                "reliability_score": sc["reliability_score"],
                "route_type":        "🟢 Direct",
            })

        # ── No trains on this route ───────────────────────────────────────────
        if not scored_rows:
            st.markdown(f"""
            <div style="
                background: linear-gradient(135deg, #2c1a1a, #3a1f1f);
                border: 1px solid #7b2222;
                border-radius: 14px;
                padding: 32px;
                text-align: center;
                margin: 20px 0;
            ">
                <div style="font-size:3rem">🚫</div>
                <div style="font-size:1.5rem;font-weight:700;color:#ff6b6b;margin-top:10px">
                    No Direct Trains on This Route
                </div>
                <div style="font-size:1rem;color:#c0a0a0;margin-top:10px">
                    No trains found running directly from <b style="color:white">{src}</b>
                    to <b style="color:white">{dest}</b> in our dataset.
                </div>
                <div style="font-size:0.9rem;color:#8892b0;margin-top:14px">
                    💡 Try selecting a nearby major junction (e.g. Delhi → Mumbai Central, 
                    Howrah → Chennai Central) or check the IRCTC website for connecting trains.
                </div>
            </div>
            """, unsafe_allow_html=True)
            st.stop()

        # ── Build full ranked list + top-3 display slice ─────────────────────
        df_all = (
            pd.DataFrame(scored_rows)
            .sort_values("reliability_score", ascending=False)
            .reset_index(drop=True)
        )
        df_scored = df_all.head(3)   # top 3 shown as hero cards

        # ── Summary header chips ──────────────────────────────────────────────
        n_direct = int((df_scored["route_type"] == "🟢 Direct").sum())
        top_score = df_scored.iloc[0]["reliability_score"]
        top_delay = df_scored.iloc[0]["avg_delay_min"]

        kc1, kc2, kc3, kc4 = st.columns(4)
        kc1.markdown(f"""<div class="metric-card">
            <div class="value">{len(scored_rows)}</div>
            <div class="label">Trains on This Route</div></div>""", unsafe_allow_html=True)
        kc2.markdown(f"""<div class="metric-card">
            <div class="value" style="color:#2ecc71">{len(df_scored)}</div>
            <div class="label">Top Picks Shown</div></div>""", unsafe_allow_html=True)
        kc3.markdown(f"""<div class="metric-card">
            <div class="value" style="color:#2ecc71">{top_score:.0f}/100</div>
            <div class="label">Best Reliability Score</div></div>""", unsafe_allow_html=True)
        kc4.markdown(f"""<div class="metric-card">
            <div class="value" style="color:#4fc3f7">{top_delay:.1f} min</div>
            <div class="label">Best Train Avg Delay</div></div>""", unsafe_allow_html=True)

        # Season & day tip
        tip = SEASON_TIPS.get(season, "")
        st.markdown(f"""<div class="tip-box">
            📅 Travelling on <b>{travel_dow}, {travel_date.strftime('%d %B %Y')}</b> — <b>{season}</b> season.
            {"<br>" + tip if tip else ""}
        </div>""", unsafe_allow_html=True)

        st.markdown("---")

        # ── Ranked results ────────────────────────────────────────────────────
        left_col, right_col = st.columns([3, 2])

        with left_col:
            st.subheader("🏆 Top 3 Least-Delayed Trains")
            st.caption("Best 3 picks — ranked by AI Reliability Score (higher = less likely to be delayed)")

            for rank, (_, row) in enumerate(df_scored.iterrows(), 1):
                score = row["reliability_score"]
                if score >= 75:
                    rel_class = "reliability-high"
                    badge_emoji = "✅"
                elif score >= 50:
                    rel_class = "reliability-mid"
                    badge_emoji = "⚠️"
                else:
                    rel_class = "reliability-low"
                    badge_emoji = "🔴"

                delay_color = "#2ecc71" if row["avg_delay_min"] < 10 else ("#f39c12" if row["avg_delay_min"] < 25 else "#e74c3c")

                st.markdown(f"""
                <div class="route-card">
                    <span class="rank-badge">#{rank}</span>
                    <span class="train-name">{row['train_name']}</span>
                    <span style="margin-left:10px;font-size:0.8rem;color:#8892b0">No. {int(row['train_no'])}</span>
                    <br>
                    <div class="train-meta" style="margin-top:8px">
                        🚉 {row['from']} → 🏁 {row['to']} &nbsp;|&nbsp; {row['route_type']}
                    </div>
                    <div style="margin-top:10px;display:flex;gap:24px;flex-wrap:wrap">
                        <span>⏱️ Avg Delay: <b style="color:{delay_color}">{row['avg_delay_min']} min</b></span>
                        <span>✅ On-Time: <b class="{rel_class}">{row['pct_ontime']:.1f}%</b></span>
                        <span>⚠️ Sig. Delay: <b>{row['pct_sig_delay']:.1f}%</b></span>
                        <span>🏅 Reliability: <b class="{rel_class}">{score:.0f}/100</b> {badge_emoji}</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # ── "See all trains" expander (ranks 4+) ──────────────────────────────
        remaining = df_all.iloc[3:].reset_index(drop=True)
        if not remaining.empty:
            with st.expander(
                f"👇 See all {len(remaining)} other train(s) on this route",
                expanded=False
            ):
                st.caption("Additional trains on this route — ranked by reliability score")
                for rank, (_, row) in enumerate(remaining.iterrows(), 4):
                    score = row["reliability_score"]
                    if score >= 75:
                        rel_class = "reliability-high"; badge_emoji = "✅"
                    elif score >= 50:
                        rel_class = "reliability-mid"; badge_emoji = "⚠️"
                    else:
                        rel_class = "reliability-low"; badge_emoji = "🔴"
                    delay_color = "#2ecc71" if row["avg_delay_min"] < 10 else ("#f39c12" if row["avg_delay_min"] < 25 else "#e74c3c")
                    st.markdown(f"""
                    <div class="route-card" style="opacity:0.85">
                        <span class="rank-badge" style="background:#4a5568">#{rank}</span>
                        <span class="train-name">{row['train_name']}</span>
                        <span style="margin-left:10px;font-size:0.8rem;color:#8892b0">No. {int(row['train_no'])}</span>
                        <br>
                        <div class="train-meta" style="margin-top:8px">
                            🚉 {row['from']} → 🏁 {row['to']} &nbsp;|&nbsp; {row['route_type']}
                        </div>
                        <div style="margin-top:10px;display:flex;gap:24px;flex-wrap:wrap">
                            <span>⏱️ Avg Delay: <b style="color:{delay_color}">{row['avg_delay_min']} min</b></span>
                            <span>✅ On-Time: <b class="{rel_class}">{row['pct_ontime']:.1f}%</b></span>
                            <span>⚠️ Sig. Delay: <b>{row['pct_sig_delay']:.1f}%</b></span>
                            <span>🏅 Reliability: <b class="{rel_class}">{score:.0f}/100</b> {badge_emoji}</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

        with right_col:
            st.subheader("📊 Reliability Comparison")

            top_n_chart = df_scored.copy()  # already top 3
            top_n_chart["short_name"] = top_n_chart["train_name"].apply(
                lambda x: x[:22] + "…" if len(x) > 22 else x
            )

            # Bar chart — reliability scores
            fig_bar = px.bar(
                top_n_chart[::-1],
                x="reliability_score", y="short_name",
                orientation="h",
                color="reliability_score",
                color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
                range_color=[0, 100],
                text=top_n_chart[::-1]["reliability_score"].apply(lambda v: f"{v:.0f}"),
                labels={"reliability_score": "Reliability Score", "short_name": "Train"},
            )
            fig_bar.update_traces(textposition="outside")
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"), height=max(280, len(top_n_chart) * 34),
                coloraxis_showscale=False,
                margin=dict(l=10, r=60, t=10, b=10),
                xaxis=dict(range=[0, 115]),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

            # Scatter: avg delay vs reliability
            st.subheader("⏱️ Delay vs Reliability")
            fig_sc = px.scatter(
                df_scored.head(15),
                x="avg_delay_min", y="reliability_score",
                color="reliability_score",
                hover_name="train_name",
                size=[10] * min(15, len(df_scored)),
                color_continuous_scale=["#e74c3c", "#f39c12", "#2ecc71"],
                range_color=[0, 100],
                labels={"avg_delay_min": "Avg Delay (min)", "reliability_score": "Reliability Score"},
            )
            fig_sc.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="white"), height=280,
                coloraxis_showscale=False,
                margin=dict(t=10, b=40),
            )
            st.plotly_chart(fig_sc, use_container_width=True)

        # ── Full results table ────────────────────────────────────────────────
        st.markdown("---")
        with st.expander("📋 View Full Results Table", expanded=False):
            display_df = df_all[[   # use df_all so all trains appear
                "train_no", "train_name", "from", "to",
                "route_type", "avg_delay_min", "pct_ontime",
                "pct_sig_delay", "reliability_score"
            ]].rename(columns={
                "train_no":          "Train #",
                "train_name":        "Train Name",
                "from":              "From",
                "to":                "To",
                "route_type":        "Route Type",
                "avg_delay_min":     "Avg Delay (min)",
                "pct_ontime":        "On-Time %",
                "pct_sig_delay":     "Sig. Delay %",
                "reliability_score": "Reliability Score",
            })
            st.dataframe(
                display_df.style.background_gradient(
                    subset=["Reliability Score"], cmap="RdYlGn", vmin=0, vmax=100
                ).background_gradient(
                    subset=["Avg Delay (min)"], cmap="RdYlGn_r", vmin=0, vmax=60
                ),
                use_container_width=True
            )

        # ── Pro tips ─────────────────────────────────────────────────────────
        st.markdown("---")
        st.subheader("💡 AI Travel Tips")
        tc1, tc2, tc3 = st.columns(3)
        with tc1:
            st.info("""**🏅 Best Choice**  
Pick the **#1 ranked train** for the lowest delay risk.  
Rajdhani & Shatabdi Express trains typically score higher due to priority scheduling.""")
        with tc2:
            st.warning("""**📅 Day Matters**  
Friday & Sunday trains are most crowded — higher delay probability.  
Mon–Wed departures tend to run more punctually.""")
        with tc3:
            season_emoji = {"Winter": "❄️", "Summer": "☀️", "Monsoon": "🌧️", "Post-Monsoon": "🍂"}.get(season, "🗓️")
            st.success(f"""**{season_emoji} {season} Season**  
{SEASON_TIPS.get(season, 'Check live NTES for real-time status before boarding.')}""")

