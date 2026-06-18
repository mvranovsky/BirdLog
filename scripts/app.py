import streamlit as st
import pandas as pd
from pathlib import Path

st.set_page_config(page_title="BirdLog", layout="wide")

st.title("BirdLog — Falcon Nest Monitor")

# --- Sidebar: file picker ---
st.sidebar.header("Settings")
csv_path = st.sidebar.text_input("Events CSV path", value="output/events.csv")

COLUMNS = [
    "video_file", "event_type", "timestamp_sec", "frame_id",
    "track_id", "confidence", "clip_path", "sex", "prey",
]

@st.cache_data
def load_events(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(p)
    for col in COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df["timestamp_sec"] = pd.to_numeric(df["timestamp_sec"], errors="coerce").fillna(0.0)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0)
    df["clip_path"] = df["clip_path"].fillna("").astype(str)
    return df

df = load_events(csv_path)

if df.empty:
    st.info("No events found. Run the pipeline first or select a valid CSV path.")
    st.stop()

# --- Sidebar: filters ---
event_types = sorted(df["event_type"].dropna().unique().tolist())
selected_types = st.sidebar.multiselect("Event type", event_types, default=event_types)

min_conf = float(df["confidence"].min())
max_conf = float(df["confidence"].max())
if min_conf < max_conf:
    conf_threshold = st.sidebar.slider(
        "Min confidence", min_value=min_conf, max_value=max_conf,
        value=min_conf, step=0.01, format="%.2f",
    )
else:
    conf_threshold = min_conf

# Date range derived from video_file name (e.g. nest_2026-06-01.mp4)
df["_date"] = df["video_file"].str.extract(r"(\d{4}-\d{2}-\d{2})")[0]
has_dates = df["_date"].notna().any()
if has_dates:
    dates = pd.to_datetime(df["_date"].dropna()).sort_values()
    d_min, d_max = dates.min().date(), dates.max().date()
    date_range = st.sidebar.date_input("Date range", value=(d_min, d_max))
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        d_from, d_to = date_range
    else:
        d_from, d_to = d_min, d_max

# --- Apply filters ---
filtered = df.copy()
if selected_types:
    filtered = filtered[filtered["event_type"].isin(selected_types)]
filtered = filtered[filtered["confidence"] >= conf_threshold]
if has_dates:
    mask = (
        filtered["_date"].isna() |
        (
            (pd.to_datetime(filtered["_date"]) >= pd.Timestamp(d_from)) &
            (pd.to_datetime(filtered["_date"]) <= pd.Timestamp(d_to))
        )
    )
    filtered = filtered[mask]

display_cols = [c for c in COLUMNS if c in filtered.columns]
filtered_display = filtered[display_cols].reset_index(drop=True)

st.subheader(f"Events ({len(filtered_display)} total)")

# --- Event table with row selection ---
if "selected_row" not in st.session_state:
    st.session_state.selected_row = None

event = st.dataframe(
    filtered_display,
    use_container_width=True,
    on_select="rerun",
    selection_mode="single-row",
)

selected_rows = event.selection.rows if hasattr(event, "selection") else []
if selected_rows:
    st.session_state.selected_row = selected_rows[0]

# --- Inline clip player ---
if st.session_state.selected_row is not None:
    idx = st.session_state.selected_row
    if idx < len(filtered_display):
        row = filtered_display.iloc[idx]
        clip = str(row.get("clip_path", "")).strip()
        if clip and Path(clip).exists():
            st.subheader("Selected clip")
            st.video(clip)
        elif clip:
            st.warning(f"Clip not found: {clip}")

# --- Hourly chart ---
st.subheader("Events per Hour of Day")
if not filtered_display.empty:
    filtered_display["_hour"] = (
        (filtered_display["timestamp_sec"] % 86400) / 3600
    ).astype(int)
    hourly = (
        filtered_display.groupby("_hour").size()
        .reindex(range(24), fill_value=0)
        .rename("count")
    )
    st.bar_chart(hourly)
else:
    st.info("No events to chart.")
