from pathlib import Path
from datetime import timedelta
import json
import re

import pandas as pd
import streamlit as st
import plotly.express as px

# One consistent device/access colour standard used across the dashboard.
ACCESS_TYPE_COLORS = {"Mobile": "#0866C6", "Web": "#80C7F7", "Unknown": "#FF2B2B"}
DEVICE_TYPE_COLORS = {
    "Mobile Views": ACCESS_TYPE_COLORS["Mobile"],
    "Web Views": ACCESS_TYPE_COLORS["Web"],
    "Unknown Device Views": ACCESS_TYPE_COLORS["Unknown"],
    "Mobile": ACCESS_TYPE_COLORS["Mobile"],
    "Web": ACCESS_TYPE_COLORS["Web"],
    "Unknown": ACCESS_TYPE_COLORS["Unknown"],
}

MOBILE_PATTERN = (
    r"android|iphone|ipad|ipod|ios|windows phone|opera mini|"
    r"blackberry|mobile|dart/\d+(?:\.\d+)*\s*\(dart:io\)"
)
WEB_PATTERN = r"windows nt|windows|macintosh|mac os|linux|x11|cros|chrome os|browser"
KEYWORD_FIELDS = ["search", "keyword", "query", "q", "search_term", "keyword_search", "term"]


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HaloDish AI Analytic Dashboard",
    page_icon="🍽️",
    layout="wide",
)

st.title("🍽️ HaloDish AI Analytic Dashboard")


# ============================================================
# DATA LOCATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"


# ============================================================
# CACHED DATA LOADING & PREPROCESSING
# ============================================================

def _normalise_identifier(value):
    """Normalise numeric IDs such as 1822.0 and '1822' for safe matching."""
    if pd.isna(value):
        return None
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "none", "null"}:
        return None
    match = re.search(r"\d+", raw)
    return match.group(0) if match else raw


def _clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def _safe_action_dict(value):
    """Parse event_action JSON safely; return an empty dict for non-JSON values."""
    if isinstance(value, dict):
        return value
    if pd.isna(value):
        return {}
    raw = str(value).strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}


def _extract_tourist_spot_id(value):
    if pd.isna(value):
        return pd.NA
    raw = str(value).strip()
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and parsed.get("tourist_spot_id") is not None:
            return str(parsed["tourist_spot_id"]).strip()
    except (json.JSONDecodeError, TypeError, ValueError):
        pass
    match = re.search(r'"tourist_spot_id"\s*:\s*"?(\d+)"?', raw)
    return match.group(1) if match else pd.NA


def _extract_keyword(action):
    for field in KEYWORD_FIELDS:
        value = action.get(field)
        if isinstance(value, (str, int, float)) and not pd.isna(value):
            cleaned = str(value).strip()
            if cleaned and cleaned.lower() not in {"nan", "none", "null"}:
                return cleaned
    return ""


def _read_csv_safe(filename: str, **kwargs):
    """Read a CSV and return (DataFrame, error_message) so cached functions stay pure."""
    file_path = DATA_DIR / filename
    if not file_path.is_file():
        return None, (
            f"Required dataset not found: {file_path}\n"
            "Check that the file is inside the 'Data' folder and that its "
            "name matches exactly, including capitalization and extension."
        )
    try:
        return pd.read_csv(file_path, **kwargs), None
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as exc:
        return None, (
            f"Could not read `{filename}`: {exc}\n"
            "Check that the file is a valid CSV. If it ends in `.gz`, make "
            "sure it is actually gzip-compressed."
        )


def _get_available_cols(filename: str, desired_cols: list[str]) -> list[str] | None:
    """Return intersection of desired columns and CSV header, or None if header check fails."""
    file_path = DATA_DIR / filename
    if not file_path.is_file():
        return None
    try:
        header = pd.read_csv(file_path, nrows=0).columns.tolist()
        return [col for col in desired_cols if col in header]
    except Exception:
        return None


@st.cache_data(show_spinner=False, max_entries=4)
def load_dashboard_data(logs_filename: str, tourist_file_name: str):
    errors = []

    desired_log_cols = [
        "created_at",
        "custom_user_agent",
        "user_agent",
        "user_access_type",
        "event_type",
        "event_action",
        "ip_address",
        "user_id_id",
    ]
    log_cols = _get_available_cols(logs_filename, desired_log_cols)
    logs_df, err = _read_csv_safe(
        logs_filename,
        usecols=log_cols,
        low_memory=False,
    )
    if err:
        errors.append(err)
        logs_df = pd.DataFrame()

    desired_spot_cols = [
        "event_type",
        "event_action",
        "created_at",
        "ip_address",
        "user_location",
        "user_id_id",
    ]
    spot_cols = _get_available_cols("tourist_spot_logs.csv", desired_spot_cols)
    spot_logs_df, err = _read_csv_safe(
        "tourist_spot_logs.csv",
        usecols=spot_cols,
        low_memory=False,
    )
    if err:
        errors.append(err)
        spot_logs_df = pd.DataFrame()

    restaurants_df, err = _read_csv_safe("restaurant_sheet.csv", low_memory=False)
    if err:
        errors.append(err)
        restaurants_df = pd.DataFrame()

    desired_tourist_cols = ["Name", "slug_data"]
    tourist_cols = _get_available_cols(tourist_file_name, desired_tourist_cols)
    tourists_df, err = _read_csv_safe(
        tourist_file_name,
        usecols=tourist_cols,
        low_memory=False,
    )
    if err:
        errors.append(err)
        tourists_df = pd.DataFrame()

    desired_view_cols = ["created_at", "restaurant_code", "Name", "event_type"]
    view_cols = _get_available_cols("restaurant_views_4digit_matched.csv", desired_view_cols)
    views_df, err = _read_csv_safe(
        "restaurant_views_4digit_matched.csv",
        usecols=view_cols,
        low_memory=False,
    )
    if err:
        errors.append(err)
        views_df = pd.DataFrame()

    if errors:
        return {
            "errors": errors,
            "counts": {
                "logs": len(logs_df),
                "restaurants": len(restaurants_df),
                "tourists": len(tourists_df),
                "restaurant_views": 0,
            },
        }

    # Prepare restaurant views
    required_restaurant_view_cols = {"created_at", "restaurant_code", "Name"}
    missing_restaurant_cols = required_restaurant_view_cols - set(views_df.columns)
    if missing_restaurant_cols:
        return {
            "errors": [
                "The restaurant views dataset is missing required column(s): "
                + ", ".join(sorted(missing_restaurant_cols))
            ],
            "counts": {
                "logs": len(logs_df),
                "restaurants": len(restaurants_df),
                "tourists": len(tourists_df),
                "restaurant_views": 0,
            },
        }

    views_df["created_at"] = pd.to_datetime(views_df["created_at"], errors="coerce", utc=True)
    views_df = views_df[views_df["created_at"].notna()].copy()
    if not views_df.empty:
        views_df["view_date"] = views_df["created_at"].dt.date
        views_df["view_hour"] = views_df["created_at"].dt.hour.astype("int16")
        views_df["view_day"] = views_df["created_at"].dt.day_name().astype("category")
        if "Name" in views_df.columns:
            views_df["Name"] = views_df["Name"].astype("string").str.strip()

    # Prepare logs and vectorized access classification
    has_access_cols = bool({"custom_user_agent", "user_agent"}.intersection(logs_df.columns))
    if has_access_cols:
        if "user_access_type" not in logs_df.columns:
            custom_s = (
                logs_df["custom_user_agent"].astype("string").fillna("").str.strip().str.lower()
                if "custom_user_agent" in logs_df.columns
                else pd.Series("", index=logs_df.index, dtype="string")
            )
            std_s = (
                logs_df["user_agent"].astype("string").fillna("").str.strip().str.lower()
                if "user_agent" in logs_df.columns
                else pd.Series("", index=logs_df.index, dtype="string")
            )
            missing_vals = {"", "nan", "none", "null", "nat"}
            custom_s = custom_s.where(~custom_s.isin(missing_vals), "")
            std_s = std_s.where(~std_s.isin(missing_vals), "")

            is_mobile = (
                custom_s.str.contains(MOBILE_PATTERN, case=False, regex=True, na=False)
                | std_s.str.contains(MOBILE_PATTERN, case=False, regex=True, na=False)
            )
            is_web = (
                custom_s.str.contains(WEB_PATTERN, case=False, regex=True, na=False)
                | std_s.str.contains(WEB_PATTERN, case=False, regex=True, na=False)
            )
            access_series = pd.Series("Unknown", index=logs_df.index, dtype="string")
            access_series = access_series.where(~is_web, "Web")
            access_series = access_series.where(~is_mobile, "Mobile")
            logs_df["user_access_type"] = access_series.astype("category")
        else:
            cleaned = (
                logs_df["user_access_type"]
                .astype("string")
                .str.strip()
                .str.title()
                .replace({"": "Unknown", "Nan": "Unknown", "None": "Unknown"})
                .fillna("Unknown")
            )
            logs_df["user_access_type"] = cleaned.where(
                cleaned.isin(["Mobile", "Web", "Unknown"]), "Unknown"
            ).astype("category")

    if "created_at" in logs_df.columns:
        logs_df["created_at"] = pd.to_datetime(logs_df["created_at"], errors="coerce", utc=True)
        logs_df["event_date"] = logs_df["created_at"].dt.date

    if "event_type" in logs_df.columns:
        logs_df["_event_type_clean"] = (
            logs_df["event_type"].astype("string").str.strip().str.lower().astype("category")
        )

    # Restaurant name lookup
    restaurant_name_lookup = {}
    if not views_df.empty and {"restaurant_code", "Name"}.issubset(views_df.columns):
        lookup_source = views_df[["restaurant_code", "Name"]].dropna().drop_duplicates()
        for code_val, name_val in zip(lookup_source["restaurant_code"], lookup_source["Name"]):
            key = _normalise_identifier(code_val)
            if key and key not in restaurant_name_lookup:
                restaurant_name_lookup[key] = _clean_text(name_val)

    if not restaurants_df.empty:
        id_candidates = ["restaurant_id", "id", "restaurant_code", "code"]
        name_candidates = ["Name", "name", "restaurant_name", "title"]
        id_col = next((c for c in id_candidates if c in restaurants_df.columns), None)
        name_col = next((c for c in name_candidates if c in restaurants_df.columns), None)
        if id_col and name_col:
            for code_val, name_val in zip(restaurants_df[id_col], restaurants_df[name_col]):
                if pd.notna(code_val) and pd.notna(name_val):
                    key = _normalise_identifier(code_val)
                    if key and key not in restaurant_name_lookup:
                        restaurant_name_lookup[key] = _clean_text(name_val)

    # Pre-extract restaurant view events from logs
    restaurant_event_views = pd.DataFrame()
    if {"_event_type_clean", "event_action"}.issubset(logs_df.columns):
        view_mask = logs_df["_event_type_clean"].eq("view")
        view_sub = logs_df.loc[view_mask, [c for c in [
            "created_at", "event_date", "event_action", "user_access_type", "user_id_id", "ip_address"
        ] if c in logs_df.columns]].copy()

        actions = view_sub["event_action"].map(_safe_action_dict)
        rest_ids = actions.map(lambda item: _normalise_identifier(item.get("restaurant_id")))
        view_sub["_restaurant_id"] = rest_ids
        view_sub = view_sub.dropna(subset=["_restaurant_id"]).copy()

        if "created_at" in view_sub.columns:
            view_sub = view_sub.dropna(subset=["created_at"]).copy()
            view_sub["View Date"] = view_sub["created_at"].dt.date

        if not view_sub.empty:
            view_sub["Restaurant ID"] = view_sub["_restaurant_id"].astype("string")
            view_sub["Restaurant"] = (
                view_sub["Restaurant ID"]
                .map(restaurant_name_lookup)
                .fillna("Unmatched restaurant (ID " + view_sub["Restaurant ID"] + ")")
                .astype("string")
            )
            if "user_access_type" in view_sub.columns:
                view_sub["Access Type"] = view_sub["user_access_type"].astype("string")
            else:
                view_sub["Access Type"] = "Unknown"
            view_sub.drop(columns=["event_action", "_restaurant_id"], errors="ignore", inplace=True)
            restaurant_event_views = view_sub

    # Pre-extract search events from logs
    search_events = pd.DataFrame()
    if {"_event_type_clean", "event_action"}.issubset(logs_df.columns):
        search_mask = logs_df["_event_type_clean"].eq("search")
        search_sub = logs_df.loc[search_mask, [c for c in [
            "created_at", "event_date", "event_action", "user_access_type"
        ] if c in logs_df.columns]].copy()
        if not search_sub.empty:
            actions = search_sub["event_action"].map(_safe_action_dict)
            search_sub["Keyword"] = actions.map(_extract_keyword).astype("string")
            search_sub["Search Target"] = actions.map(
                lambda action: _clean_text(action.get("target")) or "Not recorded"
            ).astype("string")
            if "created_at" in search_sub.columns:
                search_sub["Search Date"] = search_sub["created_at"].dt.date
            if "user_access_type" in search_sub.columns:
                search_sub["Access Type"] = search_sub["user_access_type"].astype("string")
            else:
                search_sub["Access Type"] = "Unknown"
            search_sub.drop(columns=["event_action"], errors="ignore", inplace=True)
            search_events = search_sub

    # Pre-process tourist views
    tourist_views = pd.DataFrame()
    tourist_status = "ok"
    if not {"event_type", "event_action", "created_at"}.issubset(spot_logs_df.columns):
        tourist_status = "missing_log_cols"
    elif not {"Name", "slug_data"}.issubset(tourists_df.columns):
        tourist_status = "missing_lookup_cols"
    else:
        tourist_lookup = tourists_df[["Name", "slug_data"]].copy()
        tourist_lookup["tourist_spot_id"] = (
            tourist_lookup["slug_data"].astype("string").str.extract(r"(\d+)", expand=False)
        )
        tourist_lookup["Name"] = tourist_lookup["Name"].astype("string").str.strip()
        tourist_lookup = (
            tourist_lookup.dropna(subset=["tourist_spot_id", "Name"])
            .drop_duplicates(subset=["tourist_spot_id"], keep="first")
        )

        tv = spot_logs_df.loc[
            spot_logs_df["event_type"].astype("string").str.strip().str.lower().eq("view")
        ].copy()
        tv["tourist_spot_id"] = tv["event_action"].map(_extract_tourist_spot_id).astype("string")
        tv["tourist_spot_id"] = tv["tourist_spot_id"].str.extract(r"(\d+)", expand=False)
        tv = tv.dropna(subset=["tourist_spot_id"]).copy()
        tv["created_at"] = pd.to_datetime(tv["created_at"], errors="coerce", utc=True)
        tv = tv.dropna(subset=["created_at"]).copy()

        if not tv.empty:
            tv = tv.merge(
                tourist_lookup[["tourist_spot_id", "Name"]],
                on="tourist_spot_id",
                how="left",
            )
            tv["Name"] = tv["Name"].fillna(
                "Unknown tourist spot (ID " + tv["tourist_spot_id"] + ")"
            )
            tv["view_date"] = tv["created_at"].dt.date
            tv["view_hour"] = tv["created_at"].dt.hour.astype("int16")
            tv["view_day"] = tv["created_at"].dt.day_name().astype("category")
            tv.drop(columns=["event_action"], errors="ignore", inplace=True)
        tourist_views = tv

    # Slim logs table for User Access inspection & counts
    slim_log_cols = [
        c for c in [
            "created_at", "event_date", "user_access_type", "_event_type_clean",
            "custom_user_agent", "user_agent", "event_type", "event_action",
            "ip_address", "user_id_id"
        ] if c in logs_df.columns
    ]
    logs_slim = logs_df[slim_log_cols].copy()

    return {
        "errors": [],
        "counts": {
            "logs": len(logs_df),
            "restaurants": len(restaurants_df),
            "tourists": len(tourists_df),
            "restaurant_views": len(views_df),
        },
        "has_access_cols": has_access_cols,
        "log_columns": logs_df.columns.tolist(),
        "spot_log_columns": spot_logs_df.columns.tolist(),
        "tourist_columns": tourists_df.columns.tolist(),
        "logs_slim": logs_slim,
        "views_df": views_df,
        "restaurant_event_views": restaurant_event_views,
        "search_events": search_events,
        "tourist_views": tourist_views,
        "tourist_status": tourist_status,
    }


if (DATA_DIR / "Tourist_Data_Updated.csv").is_file():
    tourist_file_name = "Tourist_Data_Updated.csv"
elif (DATA_DIR / "tourist_extracted_data.csv").is_file():
    tourist_file_name = "tourist_extracted_data.csv"
else:
    tourist_file_name = "Tourist_Data_Updated.csv"

logs_filename = next(
    (
        filename
        for filename in [
            "dineout_logs_202609170953.csv",
            "dineout_logs_202609170953.csv.gz",
        ]
        if (DATA_DIR / filename).is_file()
    ),
    "dineout_logs_202609170953.csv",
)

with st.spinner("Loading HaloDish datasets..."):
    bundle = load_dashboard_data(logs_filename, tourist_file_name)

if bundle["errors"]:
    for msg in bundle["errors"]:
        lines = msg.split("\n", 1)
        st.error(lines[0])
        if len(lines) > 1:
            st.caption(lines[1])
    st.stop()

st.success("All datasets loaded successfully.")

counts = bundle["counts"]
logs = bundle["logs_slim"]
restaurant_views_data = bundle["views_df"]
restaurant_event_views = bundle["restaurant_event_views"]
search_events = bundle["search_events"]
tourist_views = bundle["tourist_views"]


# ============================================================
# CONSISTENT, USER-FRIENDLY DATE FILTER
# ============================================================

def friendly_date_range(dataframe, date_column, label, key_prefix):
    """Offer quick date presets plus a bounded custom date range."""
    if dataframe.empty or date_column not in dataframe.columns:
        return None, None

    available_dates = pd.Series(dataframe[date_column]).dropna()
    if available_dates.empty:
        return None, None

    first_date = min(available_dates)
    last_date = max(available_dates)
    preset_options = [
        "All available dates",
        "Last 7 days",
        "Last 30 days",
        "Last 90 days",
        "This month",
        "Custom date range",
    ]

    st.markdown(f"**{label}**")
    st.caption(
        f"Data available from {first_date.strftime('%d %b %Y')} "
        f"to {last_date.strftime('%d %b %Y')}. Choose a quick period or set your own dates."
    )
    preset = st.selectbox(
        "Quick date selection",
        preset_options,
        index=0,
        key=f"{key_prefix}_preset",
        help="Choose a common reporting period, or select Custom date range to choose exact dates.",
    )

    if preset == "All available dates":
        selected_start, selected_end = first_date, last_date
    elif preset == "Last 7 days":
        selected_end = last_date
        selected_start = max(first_date, last_date - timedelta(days=6))
    elif preset == "Last 30 days":
        selected_end = last_date
        selected_start = max(first_date, last_date - timedelta(days=29))
    elif preset == "Last 90 days":
        selected_end = last_date
        selected_start = max(first_date, last_date - timedelta(days=89))
    elif preset == "This month":
        selected_end = last_date
        selected_start = max(first_date, last_date.replace(day=1))
    else:
        chosen_range = st.date_input(
            "Choose start and end dates",
            value=(first_date, last_date),
            min_value=first_date,
            max_value=last_date,
            format="DD/MM/YYYY",
            key=f"{key_prefix}_custom_range",
            help="Select the start date first, then select the end date. Both dates are inclusive.",
        )
        if isinstance(chosen_range, (tuple, list)) and len(chosen_range) == 2:
            selected_start, selected_end = chosen_range
        elif isinstance(chosen_range, (tuple, list)) and len(chosen_range) == 1:
            selected_start = selected_end = chosen_range[0]
            st.info("Select an end date to complete your custom date range.")
        else:
            selected_start, selected_end = first_date, last_date

    if selected_start > selected_end:
        selected_start, selected_end = selected_end, selected_start

    st.caption(
        f"**Applied period:** {selected_start.strftime('%d %B %Y')} – "
        f"{selected_end.strftime('%d %B %Y')}"
    )
    return selected_start, selected_end


# ============================================================
# KEY PERFORMANCE INDICATORS
# ============================================================

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Events", f"{counts['logs']:,}")
col2.metric("Restaurants", f"{counts['restaurants']:,}")
col3.metric("Tourist Records", f"{counts['tourists']:,}")
col4.metric("Restaurant Views", f"{counts['restaurant_views']:,}")


# ============================================================
# USER ACCESS TYPE: MOBILE, WEB AND UNKNOWN
# ============================================================

st.divider()
st.header("📱 User Access Type Analysis")
st.write(
    "This section classifies log records as Mobile, Web or Unknown using "
    "`custom_user_agent` and `user_agent`. The classification is based on "
    "user-agent text, so it is an analytical estimate rather than verified "
    "device information."
)

if not bundle["has_access_cols"]:
    st.warning(
        "User access analysis could not run because neither "
        "`custom_user_agent` nor `user_agent` was found in the log dataset. "
        "Available columns: " + ", ".join(map(str, bundle["log_columns"]))
    )
else:
    access_counts = (
        logs["user_access_type"]
        .value_counts()
        .reindex(["Mobile", "Web", "Unknown"], fill_value=0)
        .rename_axis("Access Type")
        .reset_index(name="Records")
    )
    total_access_records = int(access_counts["Records"].sum())
    access_counts["Percentage"] = (
        access_counts["Records"] / total_access_records * 100
        if total_access_records else 0
    )

    mobile_count = int(access_counts.loc[access_counts["Access Type"] == "Mobile", "Records"].iloc[0])
    web_count = int(access_counts.loc[access_counts["Access Type"] == "Web", "Records"].iloc[0])
    unknown_count = int(access_counts.loc[access_counts["Access Type"] == "Unknown", "Records"].iloc[0])

    access_kpis = st.columns(4)
    access_kpis[0].metric("Total Classified Records", f"{total_access_records:,}")
    access_kpis[1].metric(
        "Mobile Records",
        f"{mobile_count:,}",
        f"{mobile_count / total_access_records * 100:.2f}%" if total_access_records else "0%",
    )
    access_kpis[2].metric(
        "Web Records",
        f"{web_count:,}",
        f"{web_count / total_access_records * 100:.2f}%" if total_access_records else "0%",
    )
    access_kpis[3].metric(
        "Unknown Records",
        f"{unknown_count:,}",
        f"{unknown_count / total_access_records * 100:.2f}%" if total_access_records else "0%",
    )

    access_chart_left, access_chart_right = st.columns(2)

    with access_chart_left:
        fig_access_pie = px.pie(
            access_counts,
            names="Access Type",
            values="Records",
            hole=0.48,
            title="Share of Records by User Access Type",
            color="Access Type",
            color_discrete_map=ACCESS_TYPE_COLORS,
            category_orders={"Access Type": ["Mobile", "Web", "Unknown"]},
            hover_data=["Percentage"],
        )
        fig_access_pie.update_traces(textposition="inside", textinfo="label+percent")
        fig_access_pie.update_layout(height=430)
        st.plotly_chart(fig_access_pie, use_container_width=True)

    with access_chart_right:
        fig_access_bar = px.bar(
            access_counts,
            x="Access Type",
            y="Records",
            text="Records",
            title="Mobile vs Web vs Unknown Records",
            color="Access Type",
            color_discrete_map=ACCESS_TYPE_COLORS,
            hover_data=["Percentage"],
            category_orders={"Access Type": ["Mobile", "Web", "Unknown"]},
        )
        fig_access_bar.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_access_bar.update_layout(
            height=430,
            yaxis_title="Number of Records",
            xaxis_title="User Access Type",
        )
        st.plotly_chart(fig_access_bar, use_container_width=True)

    if "event_date" in logs.columns:
        access_daily = (
            logs.dropna(subset=["event_date"])
            .groupby(["event_date", "user_access_type"], observed=False)
            .size()
            .reset_index(name="Records")
        )
        access_daily = access_daily[access_daily["Records"] > 0]
        if not access_daily.empty:
            st.subheader("📈 User Access Records Over Time")
            fig_access_trend = px.line(
                access_daily,
                x="event_date",
                y="Records",
                color="user_access_type",
                color_discrete_map=ACCESS_TYPE_COLORS,
                markers=True,
                title="Daily Mobile, Web and Unknown Records",
                labels={
                    "event_date": "Date",
                    "Records": "Number of Records",
                    "user_access_type": "User Access Type",
                },
                category_orders={"user_access_type": ["Mobile", "Web", "Unknown"]},
            )
            fig_access_trend.update_layout(height=450)
            st.plotly_chart(fig_access_trend, use_container_width=True)

    st.subheader("🔎 Inspect Records by Access Type")
    selected_access_type = st.selectbox(
        "Choose an access type to inspect",
        ["All", "Mobile", "Web", "Unknown"],
        key="user_access_type_filter",
    )
    preferred_access_columns = [
        "created_at", "user_access_type", "custom_user_agent",
        "user_agent", "event_type", "event_action", "ip_address", "user_id_id",
    ]
    access_display_columns = [c for c in preferred_access_columns if c in logs.columns]
    if access_display_columns:
        if selected_access_type != "All":
            matched_count = int(logs["user_access_type"].eq(selected_access_type).sum())
            preview_df = logs.loc[
                logs["user_access_type"].eq(selected_access_type), access_display_columns
            ].head(500)
        else:
            matched_count = len(logs)
            preview_df = logs[access_display_columns].head(500)

        st.caption(f"Showing {matched_count:,} records.")
        st.dataframe(preview_df, use_container_width=True, hide_index=True)
        st.caption(
            "The table displays up to 500 matching records for performance. "
            "The charts and KPI totals use the full dataset."
        )

    with st.expander("View access-type summary table"):
        st.dataframe(
            access_counts.assign(
                Percentage=access_counts["Percentage"].map(lambda value: f"{value:.2f}%")
            ),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# MOST VIEWED TOURIST SPOTS
# ============================================================

st.divider()
st.header("🗾 Most Viewed Tourist Spots")
st.write(
    "Tourist-spot analytics are integrated into HaloDish AI. Individual view "
    "events are matched to the tourist lookup dataset using the numeric spot ID."
)

if bundle["tourist_status"] == "missing_log_cols":
    missing = sorted({"event_type", "event_action", "created_at"} - set(bundle["spot_log_columns"]))
    st.warning(
        "Tourist-spot analytics could not run. Missing column(s) in "
        f"tourist_spot_logs.csv: {', '.join(missing)}."
    )
elif bundle["tourist_status"] == "missing_lookup_cols":
    missing = sorted({"Name", "slug_data"} - set(bundle["tourist_columns"]))
    st.warning(
        "Tourist-spot analytics could not run. The tourist lookup file needs "
        f"these column(s): {', '.join(missing)}."
    )
elif tourist_views.empty:
    st.info(
        'No individual tourist-spot view records were found. Confirm that '
        'event_action contains values such as {"tourist_spot_id": "2051"}.'
    )
else:
    tourist_start, tourist_end = friendly_date_range(
        tourist_views, "view_date", "Tourist-spot viewing period", "tourist_views"
    )

    if tourist_start is not None and tourist_end is not None:
        filtered_tourist_views = tourist_views[
            tourist_views["view_date"].between(tourist_start, tourist_end)
        ]
    else:
        filtered_tourist_views = tourist_views

    tourist_counts = (
        filtered_tourist_views.groupby(["tourist_spot_id", "Name"], dropna=False)
        .size()
        .reset_index(name="views")
        .sort_values("views", ascending=False)
    )

    total_tourist_views = len(filtered_tourist_views)
    unique_tourist_spots = filtered_tourist_views["tourist_spot_id"].nunique()
    unique_viewers = (
        filtered_tourist_views["ip_address"].nunique()
        if "ip_address" in filtered_tourist_views.columns else None
    )

    kpi_cols = st.columns(4)
    kpi_cols[0].metric("Total Tourist-Spot Views", f"{total_tourist_views:,}")
    kpi_cols[1].metric("Unique Tourist Spots Viewed", f"{unique_tourist_spots:,}")
    kpi_cols[2].metric(
        "Most Viewed Tourist Spot",
        str(tourist_counts.iloc[0]["Name"]) if not tourist_counts.empty else "N/A",
    )
    kpi_cols[3].metric(
        "Unique IP Addresses",
        f"{unique_viewers:,}" if unique_viewers is not None else "Not available",
    )

    top_n = st.slider(
        "Number of tourist spots to display",
        min_value=5, max_value=30, value=10, key="tourist_top_n",
    )
    top_tourist_spots = tourist_counts.head(top_n)

    chart_left, chart_right = st.columns(2)
    with chart_left:
        if not top_tourist_spots.empty:
            fig_tourist_top = px.bar(
                top_tourist_spots.sort_values("views"),
                x="views", y="Name", orientation="h", text="views",
                hover_data=["tourist_spot_id", "views"],
                title=f"Top {len(top_tourist_spots)} Most Viewed Tourist Spots",
                labels={"views": "View Events", "Name": "Tourist Spot"},
            )
            fig_tourist_top.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_tourist_top.update_layout(
                height=max(450, 32 * len(top_tourist_spots)),
                yaxis_title="Tourist Spot", xaxis_title="Number of Views",
            )
            st.plotly_chart(fig_tourist_top, use_container_width=True)

    with chart_right:
        if not top_tourist_spots.empty:
            fig_tourist_share = px.pie(
                top_tourist_spots, names="Name", values="views", hole=0.45,
                title="View Share Among Top Tourist Spots",
            )
            fig_tourist_share.update_layout(height=500)
            st.plotly_chart(fig_tourist_share, use_container_width=True)

    st.subheader("📅 Tourist-Spot Views Over Time")
    tourist_time_mode = st.selectbox(
        "Tourist-spot time analysis",
        ["Daily", "Hourly", "Day of Week"],
        key="tourist_time_mode",
    )

    if tourist_time_mode == "Daily":
        time_data = filtered_tourist_views.groupby("view_date").size().reset_index(name="views")
        fig_tourist_time = px.line(
            time_data, x="view_date", y="views", markers=True,
            title="Tourist-Spot Views by Date",
            labels={"view_date": "Date", "views": "View Events"},
        )
    elif tourist_time_mode == "Hourly":
        time_data = filtered_tourist_views.groupby("view_hour").size().reset_index(name="views")
        time_data["hour_label"] = time_data["view_hour"].map(lambda hour: f"{int(hour):02d}:00")
        fig_tourist_time = px.bar(
            time_data, x="hour_label", y="views", text="views",
            title="Tourist-Spot Views by Hour",
            labels={"hour_label": "Hour of Day", "views": "View Events"},
        )
        fig_tourist_time.update_traces(texttemplate="%{text:,}", textposition="outside")
    else:
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        time_data = (
            filtered_tourist_views.groupby("view_day", observed=False)
            .size().reindex(day_order, fill_value=0).rename("views").reset_index()
        )
        time_data.columns = ["view_day", "views"]
        fig_tourist_time = px.bar(
            time_data, x="view_day", y="views", text="views",
            title="Tourist-Spot Views by Day of Week",
            labels={"view_day": "Day", "views": "View Events"},
        )
        fig_tourist_time.update_traces(texttemplate="%{text:,}", textposition="outside")

    fig_tourist_time.update_layout(height=450)
    st.plotly_chart(fig_tourist_time, use_container_width=True)

    st.subheader("📈 Popular Tourist Spots Over Time")
    trend_spots = tourist_counts.head(5)["tourist_spot_id"].tolist()
    tourist_trend_data = filtered_tourist_views[
        filtered_tourist_views["tourist_spot_id"].isin(trend_spots)
    ]

    if not tourist_trend_data.empty:
        tourist_trend_daily = (
            tourist_trend_data.groupby(["view_date", "Name"])
            .size().reset_index(name="views")
        )
        fig_tourist_trend = px.line(
            tourist_trend_daily, x="view_date", y="views", color="Name",
            markers=True, title="Daily Views for the Top Five Tourist Spots",
            labels={"view_date": "Date", "views": "View Events", "Name": "Tourist Spot"},
        )
        fig_tourist_trend.update_layout(height=500)
        st.plotly_chart(fig_tourist_trend, use_container_width=True)

    if "user_location" in filtered_tourist_views.columns:
        location_counts = (
            filtered_tourist_views["user_location"].fillna("Unknown")
            .replace("", "Unknown").value_counts().head(15)
            .rename_axis("user_location").reset_index(name="views")
        )
        if location_counts["user_location"].ne("Unknown").any():
            st.subheader("🌏 Tourist-Spot Views by Recorded User Location")
            fig_locations = px.bar(
                location_counts.sort_values("views"),
                x="views", y="user_location", orientation="h",
                title="Top Recorded User Locations",
                labels={"user_location": "Recorded Location", "views": "View Events"},
            )
            fig_locations.update_layout(height=450)
            st.plotly_chart(fig_locations, use_container_width=True)

    with st.expander("View tourist-spot lookup and detailed view records"):
        st.markdown("**Tourist-spot view counts**")
        st.dataframe(
            tourist_counts.rename(columns={
                "tourist_spot_id": "Tourist Spot ID",
                "Name": "Tourist Spot",
                "views": "View Events",
            }),
            use_container_width=True, hide_index=True,
        )
        st.markdown("**Individual view records**")
        record_cols = [
            col for col in [
                "created_at", "tourist_spot_id", "Name", "event_type",
                "ip_address", "user_location", "user_id_id",
            ] if col in filtered_tourist_views.columns
        ]
        st.dataframe(
            filtered_tourist_views[record_cols].head(1000),
            use_container_width=True, hide_index=True,
        )


# ============================================================
# MOST VIEWED RESTAURANTS
# ============================================================

start_date = None
end_date = None

st.divider()
st.header("🍽️ Most Viewed Restaurants")
st.write(
    "This visualization shows the restaurants receiving the highest number "
    "of customer restaurant-view events."
)

if restaurant_views_data.empty:
    st.info("No valid restaurant-view records with a readable date were found.")
else:
    start_date, end_date = friendly_date_range(
        restaurant_views_data, "view_date", "Restaurant viewing period", "restaurant_views"
    )

    filtered_views = (
        restaurant_views_data[restaurant_views_data["view_date"].between(start_date, end_date)]
        if start_date is not None and end_date is not None
        else restaurant_views_data
    )

    if filtered_views.empty:
        st.info("No restaurant views are available for the selected date range.")
    else:
        number_of_restaurants = st.slider(
            "Number of restaurants to display",
            min_value=5, max_value=30, value=10, key="restaurant_top_n",
        )

        restaurant_views = (
            filtered_views.groupby(["restaurant_code", "Name"], dropna=False)
            .size().reset_index(name="views")
            .sort_values("views", ascending=False)
        )
        top_restaurants = restaurant_views.head(number_of_restaurants)

        fig = px.bar(
            top_restaurants.sort_values("views"),
            x="views", y="Name", orientation="h", text="views",
            title=(
                f"Top {len(top_restaurants)} Most Viewed Restaurants "
                f"({start_date} to {end_date})"
            ),
            labels={"views": "Number of Views", "Name": "Restaurant"},
        )
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig.update_layout(height=600, xaxis_title="Number of Views", yaxis_title="Restaurant")
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.header("📅 Restaurant Views Over Time")
        st.write(
            "Track when customers viewed restaurants and identify periods "
            "of high restaurant discovery activity."
        )

        time_granularity = st.selectbox(
            "Select time analysis",
            ["Daily", "Hourly", "Day of Week"],
            key="restaurant_time_granularity",
        )

        if time_granularity == "Daily":
            daily_views = filtered_views.groupby("view_date").size().reset_index(name="views")
            fig_time = px.line(
                daily_views, x="view_date", y="views", markers=True,
                title="Restaurant Views by Date",
                labels={"view_date": "Date", "views": "Number of Restaurant Views"},
            )
            fig_time.update_layout(height=500)
            st.plotly_chart(fig_time, use_container_width=True)

        elif time_granularity == "Hourly":
            hourly_views = filtered_views.groupby("view_hour").size().reset_index(name="views")
            hourly_views["hour_label"] = hourly_views["view_hour"].map(lambda hour: f"{int(hour):02d}:00")
            fig_time = px.bar(
                hourly_views, x="hour_label", y="views", text="views",
                title="Restaurant Views by Hour of Day",
                labels={"hour_label": "Time of Day", "views": "Number of Restaurant Views"},
            )
            fig_time.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_time.update_layout(height=500)
            st.plotly_chart(fig_time, use_container_width=True)

        else:
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            weekday_views = (
                filtered_views.groupby("view_day", observed=False)
                .size().reindex(day_order, fill_value=0).rename("views").reset_index()
            )
            weekday_views.columns = ["view_day", "views"]
            fig_time = px.bar(
                weekday_views, x="view_day", y="views", text="views",
                title="Restaurant Views by Day of Week",
                labels={"view_day": "Day", "views": "Number of Restaurant Views"},
            )
            fig_time.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_time.update_layout(height=500)
            st.plotly_chart(fig_time, use_container_width=True)

        st.divider()
        st.header("📈 Most Viewed Restaurants Over Time")
        st.write("Compare how the most viewed restaurants perform over the selected period.")

        top_codes = top_restaurants["restaurant_code"].tolist()
        top_restaurant_trend = filtered_views[filtered_views["restaurant_code"].isin(top_codes)]

        restaurant_daily = (
            top_restaurant_trend.groupby(["view_date", "Name"])
            .size().reset_index(name="views")
        )

        if not restaurant_daily.empty:
            fig_restaurant_trend = px.line(
                restaurant_daily, x="view_date", y="views", color="Name",
                markers=True, title="Restaurant View Trends Over Time",
                labels={"view_date": "Date", "views": "Number of Views", "Name": "Restaurant"},
            )
            fig_restaurant_trend.update_layout(height=600)
            st.plotly_chart(fig_restaurant_trend, use_container_width=True)

        st.divider()
        st.header("📋 Restaurant View Records")
        st.write(
            "Detailed restaurant-view records including restaurant name, "
            "restaurant code, viewing date and viewing time."
        )

        display_columns = [
            col for col in [
                "restaurant_code", "Name", "created_at", "view_date",
                "view_hour", "view_day", "event_type",
            ] if col in filtered_views.columns
        ]
        st.dataframe(
            filtered_views[display_columns].head(1000),
            use_container_width=True,
            hide_index=True,
        )


# ============================================================
# RESTAURANT VIEW VS SEARCH RECORD COUNTS
# ============================================================

st.subheader("📊 Restaurant View and Search Record Evaluation")
st.write(
    "Compare the volume of restaurant view events and search events recorded "
    "in the main event log. The reporting period follows the date selected in "
    "the Most Viewed Restaurants section."
)

if "_event_type_clean" in logs.columns:
    if start_date is not None and end_date is not None and "event_date" in logs.columns:
        date_mask = logs["event_date"].between(start_date, end_date)
        view_sub_counts = logs.loc[date_mask & logs["_event_type_clean"].eq("view"), ["event_date"]]
        search_sub_counts = logs.loc[date_mask & logs["_event_type_clean"].eq("search"), ["event_date"]]
    else:
        view_sub_counts = logs.loc[logs["_event_type_clean"].eq("view"), ["event_date"]] if "event_date" in logs.columns else pd.DataFrame()
        search_sub_counts = logs.loc[logs["_event_type_clean"].eq("search"), ["event_date"]] if "event_date" in logs.columns else pd.DataFrame()

    view_count_val = len(view_sub_counts)
    search_count_val = len(search_sub_counts)

    view_search_tabs = st.tabs(["👁️ View Records", "🔎 Search Records", "📈 View vs Search"])
    with view_search_tabs[0]:
        st.metric("Total View Records", f"{view_count_val:,}")
        st.caption(
            f"Reporting period: {start_date.strftime('%d/%m/%Y') if start_date else 'All available dates'}"
            f" – {end_date.strftime('%d/%m/%Y') if end_date else 'All available dates'}"
        )
        if not view_sub_counts.empty and "event_date" in view_sub_counts.columns:
            view_daily = (
                view_sub_counts.dropna(subset=["event_date"])
                .groupby("event_date").size().reset_index(name="View Records")
            )
            if not view_daily.empty:
                fig_view_records = px.line(
                    view_daily, x="event_date", y="View Records", markers=True,
                    title="View Records Over Time",
                )
                fig_view_records.update_layout(height=400)
                st.plotly_chart(fig_view_records, use_container_width=True)

    with view_search_tabs[1]:
        st.metric("Total Search Records", f"{search_count_val:,}")
        st.caption(
            f"Reporting period: {start_date.strftime('%d/%m/%Y') if start_date else 'All available dates'}"
            f" – {end_date.strftime('%d/%m/%Y') if end_date else 'All available dates'}"
        )
        if not search_sub_counts.empty and "event_date" in search_sub_counts.columns:
            search_daily = (
                search_sub_counts.dropna(subset=["event_date"])
                .groupby("event_date").size().reset_index(name="Search Records")
            )
            if not search_daily.empty:
                fig_search_records = px.line(
                    search_daily, x="event_date", y="Search Records", markers=True,
                    title="Search Records Over Time",
                )
                fig_search_records.update_layout(height=400)
                st.plotly_chart(fig_search_records, use_container_width=True)

    with view_search_tabs[2]:
        comparison = pd.DataFrame({
            "Event Type": ["View", "Search"],
            "Records": [view_count_val, search_count_val],
        })
        total_view_search = view_count_val + search_count_val
        comparison["Share (%)"] = (
            comparison["Records"] / total_view_search * 100
            if total_view_search else 0
        )
        metric_cols = st.columns(3)
        metric_cols[0].metric("View Records", f"{view_count_val:,}")
        metric_cols[1].metric("Search Records", f"{search_count_val:,}")
        metric_cols[2].metric(
            "View-to-Search Record Ratio",
            f"{view_count_val / search_count_val:.2f}:1"
            if search_count_val else "N/A",
        )
        fig_view_search = px.bar(
            comparison, x="Event Type", y="Records", color="Event Type",
            text="Records", title="View Events Compared with Search Events",
            color_discrete_map={"View": "#0866C6", "Search": "#80C7F7"},
        )
        fig_view_search.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_view_search.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig_view_search, use_container_width=True)
else:
    st.warning("The event log does not contain an `event_type` column, so view/search counts cannot be calculated.")


# ============================================================
# ADVANCED ANALYTICS 1: RESTAURANT DISCOVERY BY DEVICE
# ============================================================

st.divider()
st.header("📱 1. Restaurant Discovery & Device Intelligence")
st.write(
    "This analysis uses restaurant-specific `view` events from the main event "
    "log. Restaurant IDs are matched to the restaurant-view lookup where possible. "
    "Device attribution uses the recorded `user_access_type` field when available."
)

if not restaurant_event_views.empty:
    discovery_start, discovery_end = friendly_date_range(
        restaurant_event_views, "View Date",
        "Restaurant discovery analysis period", "restaurant_device_dates",
    )
    filtered_device_views = (
        restaurant_event_views[restaurant_event_views["View Date"].between(discovery_start, discovery_end)]
        if discovery_start is not None and discovery_end is not None
        else restaurant_event_views
    )

    if filtered_device_views.empty:
        st.info("No restaurant view events are available for the selected date range.")
    else:
        device_summary = (
            filtered_device_views.groupby("Access Type")
            .agg(
                **{
                    "Restaurant View Events": ("Restaurant ID", "size"),
                    "Unique Restaurants": ("Restaurant ID", "nunique"),
                }
            )
            .reindex(["Mobile", "Web", "Unknown"], fill_value=0)
            .reset_index()
        )
        total_device_views = int(device_summary["Restaurant View Events"].sum())
        total_device_unique = int(filtered_device_views["Restaurant ID"].nunique())
        mobile_views = int(
            device_summary.loc[device_summary["Access Type"].eq("Mobile"), "Restaurant View Events"].iloc[0]
        )
        web_views = int(
            device_summary.loc[device_summary["Access Type"].eq("Web"), "Restaurant View Events"].iloc[0]
        )
        device_kpis = st.columns(4)
        device_kpis[0].metric("Restaurant View Events", f"{total_device_views:,}")
        device_kpis[1].metric("Unique Restaurants Viewed", f"{total_device_unique:,}")
        device_kpis[2].metric("Mobile Restaurant Views", f"{mobile_views:,}")
        device_kpis[3].metric("Web Restaurant Views", f"{web_views:,}")

        device_left, device_right = st.columns(2)
        with device_left:
            fig_device_share = px.pie(
                device_summary, names="Access Type", values="Restaurant View Events",
                hole=0.48, title="Share of Restaurant Views by Access Type",
                color="Access Type", color_discrete_map=ACCESS_TYPE_COLORS,
                category_orders={"Access Type": ["Mobile", "Web", "Unknown"]},
            )
            fig_device_share.update_traces(textposition="inside", textinfo="label+percent")
            fig_device_share.update_layout(height=430)
            st.plotly_chart(fig_device_share, use_container_width=True)
        with device_right:
            fig_device_unique = px.bar(
                device_summary, x="Access Type", y="Unique Restaurants",
                color="Access Type", color_discrete_map=ACCESS_TYPE_COLORS, text="Unique Restaurants",
                category_orders={"Access Type": ["Mobile", "Web", "Unknown"]},
                title="Unique Restaurants Discovered by Device",
            )
            fig_device_unique.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_device_unique.update_layout(height=430, showlegend=False)
            st.plotly_chart(fig_device_unique, use_container_width=True)

        device_restaurant_rank = (
            filtered_device_views.groupby(["Restaurant ID", "Restaurant", "Access Type"])
            .size().reset_index(name="Views")
        )

        device_pivot = device_restaurant_rank.pivot_table(
            index=["Restaurant ID", "Restaurant"], columns="Access Type",
            values="Views", aggfunc="sum", fill_value=0,
        ).reset_index()
        for access_type in ["Mobile", "Web", "Unknown"]:
            if access_type not in device_pivot.columns:
                device_pivot[access_type] = 0
        device_pivot["Total Views"] = device_pivot[["Mobile", "Web", "Unknown"]].sum(axis=1)
        device_pivot = device_pivot.sort_values(
            ["Total Views", "Restaurant"], ascending=[False, True]
        )
        top_device_pivot = device_pivot.head(10)
        top_restaurant_order = top_device_pivot["Restaurant"].astype(str).tolist()
        top_device_restaurants = top_device_pivot.melt(
            id_vars=["Restaurant ID", "Restaurant", "Total Views"],
            value_vars=["Mobile", "Web", "Unknown"],
            var_name="Access Type", value_name="Views",
        )

        st.subheader("Top Restaurants by Mobile, Web and Unknown Access")
        if not top_device_restaurants.empty:
            fig_device_top = px.bar(
                top_device_restaurants,
                x="Views", y="Restaurant", color="Access Type",
                color_discrete_map=ACCESS_TYPE_COLORS,
                category_orders={"Access Type": ["Mobile", "Web", "Unknown"]},
                orientation="h", barmode="group",
                title="Top 10 Restaurants Ranked by Total Views (All Access Types)",
                hover_data={"Restaurant ID": True, "Total Views": ":,", "Views": ":,", "Restaurant": False},
            )
            fig_device_top.update_layout(height=650, yaxis_title="Restaurant")
            fig_device_top.update_yaxes(
                categoryorder="array", categoryarray=top_restaurant_order, autorange="reversed"
            )
            fig_device_top.update_xaxes(title="Restaurant View Events", rangemode="tozero")
            st.plotly_chart(fig_device_top, use_container_width=True)

        with st.expander("View restaurant-by-device summary"):
            summary_columns = ["Restaurant ID", "Restaurant", "Mobile", "Web", "Unknown", "Total Views"]
            st.dataframe(device_pivot[summary_columns], use_container_width=True, hide_index=True)
else:
    st.warning(
        "Restaurant-by-device analysis could not run. It requires `event_type`, "
        "`event_action`, and restaurant IDs stored in `event_action` as `restaurant_id`."
    )


# ============================================================
# ADVANCED ANALYTICS 2: SEARCH KEYWORD INTELLIGENCE
# ============================================================

st.divider()
st.header("🔎 2. Search Keyword Intelligence & Customer Intent")
st.write(
    "This section analyses actual search terms recorded in search events. "
    "It does not treat search filters such as target, limit, language or coordinates "
    "as customer keywords."
)

if not search_events.empty:
    search_start, search_end = friendly_date_range(
        search_events, "Search Date",
        "Search behaviour analysis period", "search_intelligence_dates",
    )
    filtered_search = (
        search_events[search_events["Search Date"].between(search_start, search_end)]
        if search_start is not None and search_end is not None
        else search_events
    )

    keyword_events = filtered_search[filtered_search["Keyword"].ne("")]

    search_kpis = st.columns(4)
    search_kpis[0].metric("Search Events", f"{len(filtered_search):,}")
    search_kpis[1].metric("Searches With Recorded Keywords", f"{len(keyword_events):,}")
    search_kpis[2].metric(
        "Distinct Search Keywords",
        f"{keyword_events['Keyword'].str.lower().nunique():,}" if not keyword_events.empty else "0",
    )
    search_kpis[3].metric(
        "Search Targets Recorded",
        f"{filtered_search['Search Target'].nunique():,}" if "Search Target" in filtered_search.columns else "0",
    )

    if not keyword_events.empty:
        keyword_counts = (
            keyword_events.groupby("Keyword").size()
            .reset_index(name="Searches").sort_values("Searches", ascending=False)
            .rename(columns={"Keyword": "Keyword Display"})
        )
        keyword_counts["Share"] = keyword_counts["Searches"] / keyword_counts["Searches"].sum() * 100
        keyword_top_n = st.slider(
            "Number of search keywords to display", 5, 30, 15,
            key="advanced_keyword_top_n",
        )
        keyword_left, keyword_right = st.columns(2)
        with keyword_left:
            fig_keywords = px.bar(
                keyword_counts.head(keyword_top_n).sort_values("Searches"),
                x="Searches", y="Keyword Display", orientation="h",
                text="Searches", title=f"Top {keyword_top_n} Search Keywords",
            )
            fig_keywords.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_keywords.update_layout(height=600, yaxis_title="Search Keyword")
            st.plotly_chart(fig_keywords, use_container_width=True)
        with keyword_right:
            popular_keywords = keyword_counts.head(12)["Keyword Display"].tolist()
            keyword_device = (
                keyword_events[keyword_events["Keyword"].isin(popular_keywords)]
                .groupby(["Keyword", "Access Type"]).size().reset_index(name="Searches")
                .rename(columns={"Keyword": "Keyword Display"})
            )
            fig_keyword_device = px.bar(
                keyword_device, x="Keyword Display", y="Searches",
                color="Access Type", color_discrete_map=ACCESS_TYPE_COLORS, barmode="group",
                title="Search Keyword Preference by Device",
            )
            fig_keyword_device.update_layout(height=600, xaxis_tickangle=-35)
            st.plotly_chart(fig_keyword_device, use_container_width=True)

        if "Search Date" in keyword_events.columns and keyword_events["Search Date"].notna().any():
            keyword_trend = (
                keyword_events.dropna(subset=["Search Date"])
                .groupby("Search Date").size().reset_index(name="Searches")
            )
            if not keyword_trend.empty:
                fig_keyword_trend = px.line(
                    keyword_trend, x="Search Date", y="Searches", markers=True,
                    title="Recorded Keyword Searches Over Time",
                )
                fig_keyword_trend.update_layout(height=420)
                st.plotly_chart(fig_keyword_trend, use_container_width=True)

        with st.expander("View keyword frequency and device breakdown"):
            st.dataframe(keyword_counts, use_container_width=True, hide_index=True)
    else:
        st.info(
            "The log contains search events, but the inspected event records do not "
            "contain non-empty `search`, `keyword`, `query`, `q` or equivalent text fields. "
            "The dashboard therefore shows search targets below rather than inventing keywords."
        )
        target_counts = (
            filtered_search["Search Target"].value_counts()
            .rename_axis("Search Target").reset_index(name="Search Events")
        )
        fig_targets = px.bar(
            target_counts.sort_values("Search Events"),
            x="Search Events", y="Search Target", orientation="h",
            text="Search Events", title="Search Activity by Recorded Target",
        )
        fig_targets.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig_targets.update_layout(height=420)
        st.plotly_chart(fig_targets, use_container_width=True)
else:
    st.info("No rows with `event_type = search` were found in the main event log.")


# ============================================================
# ADVANCED ANALYTICS 3: RESTAURANT POPULARITY AND ENGAGEMENT
# ============================================================

st.divider()
st.header("📊 3. Restaurant Popularity, Reach & Repeat Engagement")
st.write(
    "This analysis distinguishes restaurants with many total views from those "
    "reaching many different identifiable users. A high view count alone does not "
    "necessarily mean broad customer reach."
)

if not restaurant_event_views.empty:
    engagement = (
        restaurant_event_views[restaurant_event_views["View Date"].between(discovery_start, discovery_end)]
        if discovery_start is not None and discovery_end is not None and "View Date" in restaurant_event_views.columns
        else restaurant_event_views
    )

    if engagement.empty:
        st.info("No restaurant view events are available for the selected date range.")
    else:
        account_values = (
            engagement["user_id_id"].astype("string").str.strip()
            if "user_id_id" in engagement.columns
            else pd.Series("", index=engagement.index, dtype="string")
        )
        account_values = account_values.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        ip_values = (
            engagement["ip_address"].astype("string").str.strip()
            if "ip_address" in engagement.columns
            else pd.Series("", index=engagement.index, dtype="string")
        )
        ip_values = ip_values.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
        viewer_id = account_values.fillna(ip_values).fillna("Unidentified event")

        engagement_work = engagement[["Restaurant ID", "Restaurant", "Access Type"]].copy()
        engagement_work["Viewer Identifier"] = viewer_id

        restaurant_engagement = (
            engagement_work.groupby(["Restaurant ID", "Restaurant"], dropna=False)
            .agg(
                Views=("Restaurant ID", "size"),
                **{
                    "Distinct User/IP Identifiers": ("Viewer Identifier", "nunique"),
                    "Mobile Views": ("Access Type", lambda values: int(values.eq("Mobile").sum())),
                    "Web Views": ("Access Type", lambda values: int(values.eq("Web").sum())),
                    "Unknown Device Views": ("Access Type", lambda values: int(values.eq("Unknown").sum())),
                },
            )
            .reset_index()
        )
        for required_device_column in ["Mobile Views", "Web Views", "Unknown Device Views"]:
            restaurant_engagement[required_device_column] = pd.to_numeric(
                restaurant_engagement[required_device_column], errors="coerce"
            ).fillna(0).astype(int)

        restaurant_engagement["Views per Identifier"] = (
            restaurant_engagement["Views"]
            / restaurant_engagement["Distinct User/IP Identifiers"].replace(0, pd.NA)
        )
        restaurant_engagement["View Share (%)"] = (
            restaurant_engagement["Views"] / restaurant_engagement["Views"].sum() * 100
        )
        restaurant_engagement = restaurant_engagement.sort_values("Views", ascending=False)

        engagement_kpis = st.columns(4)
        engagement_kpis[0].metric("Restaurants Receiving Views", f"{len(restaurant_engagement):,}")
        engagement_kpis[1].metric("Restaurant View Events", f"{int(restaurant_engagement['Views'].sum()):,}")
        engagement_kpis[2].metric(
            "Distinct User/IP Identifiers",
            f"{engagement_work['Viewer Identifier'].nunique():,}",
        )
        engagement_kpis[3].metric(
            "Highest Views per Identifier",
            f"{restaurant_engagement['Views per Identifier'].max():.2f}"
            if restaurant_engagement["Views per Identifier"].notna().any() else "N/A",
        )

        engagement_top_n = st.slider(
            "Number of restaurants in engagement ranking", 5, 30, 15,
            key="engagement_top_n",
        )
        engagement_top = restaurant_engagement.head(engagement_top_n)

        engagement_left, engagement_right = st.columns(2)
        with engagement_left:
            fig_reach = px.bar(
                engagement_top.sort_values("Views"),
                x="Views", y="Restaurant", orientation="h",
                title=f"Top {engagement_top_n} Restaurants by Total Views",
                hover_data=["Distinct User/IP Identifiers", "Views per Identifier", "View Share (%)"],
            )
            fig_reach.update_layout(height=650)
            st.plotly_chart(fig_reach, use_container_width=True)
        with engagement_right:
            fig_reach_scatter = px.scatter(
                restaurant_engagement,
                x="Distinct User/IP Identifiers", y="Views",
                size="Views", hover_name="Restaurant",
                hover_data=["Restaurant ID", "Views per Identifier", "View Share (%)"],
                title="Restaurant Reach vs Repeat Viewing",
            )
            fig_reach_scatter.update_layout(height=650)
            st.plotly_chart(fig_reach_scatter, use_container_width=True)

        st.subheader("Device Mix for the Most Viewed Restaurants")
        device_columns = {
            "Mobile": "Mobile Views",
            "Web": "Web Views",
            "Unknown": "Unknown Device Views",
        }
        device_mix_rows = []
        for _, restaurant_row in engagement_top.iterrows():
            for device_label, source_column in device_columns.items():
                raw_value = restaurant_row.get(source_column, 0)
                numeric_value = pd.to_numeric(raw_value, errors="coerce")
                device_mix_rows.append({
                    "Restaurant": restaurant_row.get("Restaurant", "Unknown restaurant"),
                    "Device": device_label,
                    "Views": int(numeric_value) if pd.notna(numeric_value) else 0,
                })
        device_mix = pd.DataFrame(device_mix_rows, columns=["Restaurant", "Device", "Views"])
        device_mix["Device"] = pd.Categorical(
            device_mix["Device"], categories=["Mobile", "Web", "Unknown"], ordered=True
        )
        fig_mix = px.bar(
            device_mix, x="Restaurant", y="Views", color="Device", barmode="stack",
            color_discrete_map=ACCESS_TYPE_COLORS,
            category_orders={"Device": ["Mobile", "Web", "Unknown"]},
            title="Mobile, Web and Unknown Views by Restaurant",
        )
        fig_mix.update_layout(height=500, xaxis_tickangle=-35)
        st.plotly_chart(fig_mix, use_container_width=True)

        st.caption(
            "Interpretation note: 'Distinct User/IP Identifiers' uses the account ID when "
            "available and otherwise the IP address. Shared IPs, changing IPs and anonymous "
            "traffic can affect this proxy; it is not a verified count of individual people. "
            "'Views per Identifier' is a repeat-view intensity indicator, not a conversion rate."
        )

        with st.expander("View complete restaurant popularity and engagement table"):
            st.dataframe(
                restaurant_engagement.round({
                    "Views per Identifier": 2, "View Share (%)": 2,
                }),
                use_container_width=True, hide_index=True,
            )
else:
    st.info(
        "Restaurant engagement analysis requires restaurant view events with "
        "`restaurant_id` values in `event_action`."
    )
