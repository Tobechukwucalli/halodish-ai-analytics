from pathlib import Path
from datetime import timedelta
import json
import re

import pandas as pd
import streamlit as st
import plotly.express as px

# One consistent device/access colour standard used across the dashboard.
ACCESS_TYPE_COLORS = {"Mobile": "#0866C6", "Web": "#80C7F7", "Unknown": "#FF2B2B"}
DEVICE_TYPE_COLORS = {"Mobile Views": ACCESS_TYPE_COLORS["Mobile"], "Web Views": ACCESS_TYPE_COLORS["Web"], "Unknown Device Views": ACCESS_TYPE_COLORS["Unknown"], "Mobile": ACCESS_TYPE_COLORS["Mobile"], "Web": ACCESS_TYPE_COLORS["Web"], "Unknown": ACCESS_TYPE_COLORS["Unknown"]}


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HaloDish AI Analytic Dashboard",
    page_icon="🍽️",
    layout="wide"
)

st.title("🍽️ HaloDish AI Analytic Dashboard")


# ============================================================
# DATA LOCATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Data"


# ============================================================
# ROBUST DATA LOADING
# ============================================================

def load_csv(filename, **kwargs):
    """Load a CSV with a clear error message rather than an unhandled crash."""
    file_path = DATA_DIR / filename

    if not file_path.is_file():
        st.error(f"Required dataset not found: {file_path}")
        st.caption(
            "Check that the file is inside the 'Data' folder and that its "
            "name matches exactly, including capitalization and extension."
        )
        st.stop()

    try:
        return pd.read_csv(file_path, **kwargs)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError, ValueError) as exc:
        st.error(f"Could not read `{filename}`: {exc}")
        st.caption(
            "Check that the file is a valid CSV. If it ends in `.gz`, make "
            "sure it is actually gzip-compressed."
        )
        st.stop()


# Use the expected tourist dataset, with the legacy filename as fallback.
if (DATA_DIR / "Tourist_Data_Updated.csv").is_file():
    tourist_file_name = "Tourist_Data_Updated.csv"
elif (DATA_DIR / "tourist_extracted_data.csv").is_file():
    tourist_file_name = "tourist_extracted_data.csv"
else:
    tourist_file_name = "Tourist_Data_Updated.csv"  # load_csv reports the missing file


# Support either the plain CSV or the compressed CSV stored in GitHub.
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
    logs = load_csv(
        logs_filename,
        low_memory=False
    )
    spot_logs = load_csv(
        "tourist_spot_logs.csv",
        low_memory=False
    )
    restaurants = load_csv(
        "restaurant_sheet.csv",
        low_memory=False
    )
    tourists = load_csv(
        tourist_file_name,
        low_memory=False
    )
    restaurant_views_data = load_csv(
        "restaurant_views_4digit_matched.csv",
        low_memory=False
    )

st.success("All datasets loaded successfully.")


# ============================================================
# CONSISTENT, USER-FRIENDLY DATE FILTER
# ============================================================

def friendly_date_range(dataframe, date_column, label, key_prefix):
    """Offer quick date presets plus a bounded custom date range."""
    if dataframe.empty or date_column not in dataframe.columns:
        return None, None

    available_dates = pd.to_datetime(dataframe[date_column], errors="coerce").dropna()
    if available_dates.empty:
        return None, None

    first_date = available_dates.min().date()
    last_date = available_dates.max().date()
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
# PREPARE RESTAURANT VIEW DATA SAFELY
# ============================================================

required_restaurant_view_cols = {
    "created_at", "restaurant_code", "Name"
}
missing_restaurant_cols = required_restaurant_view_cols - set(restaurant_views_data.columns)

if missing_restaurant_cols:
    st.error(
        "The restaurant views dataset is missing required column(s): "
        + ", ".join(sorted(missing_restaurant_cols))
    )
    st.stop()

restaurant_views_data["created_at"] = pd.to_datetime(
    restaurant_views_data["created_at"],
    errors="coerce",
    utc=True
)
restaurant_views_data = restaurant_views_data[
    restaurant_views_data["created_at"].notna()
].copy()

if not restaurant_views_data.empty:
    # Keep dates consistent across all filtering and charting.
    restaurant_views_data["view_date"] = restaurant_views_data["created_at"].dt.date
    restaurant_views_data["view_hour"] = restaurant_views_data["created_at"].dt.hour
    restaurant_views_data["view_day"] = restaurant_views_data["created_at"].dt.day_name()
    restaurant_views_data["view_time"] = restaurant_views_data["created_at"].dt.strftime("%H:%M:%S")


# ============================================================
# KEY PERFORMANCE INDICATORS
# ============================================================

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Events", f"{len(logs):,}")
col2.metric("Restaurants", f"{len(restaurants):,}")
col3.metric("Tourist Records", f"{len(tourists):,}")
col4.metric("Restaurant Views", f"{len(restaurant_views_data):,}")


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

def classify_user_access(row):
    """Classify a record using the available user-agent fields."""
    custom_ua = str(row.get("custom_user_agent", "") or "").strip().lower()
    standard_ua = str(row.get("user_agent", "") or "").strip().lower()

    missing_values = {"", "nan", "none", "null", "nat"}
    if custom_ua in missing_values:
        custom_ua = ""
    if standard_ua in missing_values:
        standard_ua = ""

    # Explicit mobile operating systems/devices take priority.
    mobile_patterns = (
        r"android|iphone|ipad|ipod|ios|windows phone|opera mini|"
        r"blackberry|mobile|dart/\\d+(?:\\.\\d+)*\\s*\\(dart:io\\)"
    )
    if re.search(mobile_patterns, custom_ua) or re.search(mobile_patterns, standard_ua):
        return "Mobile"

    # Browser labels and common desktop operating systems are classified as Web.
    web_patterns = (
        r"windows nt|windows|macintosh|mac os|linux|x11|cros|"
        r"chrome os|browser"
    )
    if re.search(web_patterns, custom_ua) or re.search(web_patterns, standard_ua):
        return "Web"

    return "Unknown"


required_access_cols = {"custom_user_agent", "user_agent"}
available_access_cols = required_access_cols.intersection(logs.columns)

if not available_access_cols:
    st.warning(
        "User access analysis could not run because neither "
        "`custom_user_agent` nor `user_agent` was found in the log dataset. "
        "Available columns: " + ", ".join(map(str, logs.columns))
    )
else:
    # Preserve a pre-existing classification column if one is already present;
    # otherwise create it from the user-agent fields.
    if "user_access_type" not in logs.columns:
        logs["user_access_type"] = logs.apply(classify_user_access, axis=1)
    else:
        logs["user_access_type"] = (
            logs["user_access_type"]
            .astype("string")
            .str.strip()
            .str.title()
            .replace({"": "Unknown", "Nan": "Unknown", "None": "Unknown"})
            .fillna("Unknown")
        )
        logs.loc[
            ~logs["user_access_type"].isin(["Mobile", "Web", "Unknown"]),
            "user_access_type"
        ] = "Unknown"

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
        f"{mobile_count / total_access_records * 100:.2f}%" if total_access_records else "0%"
    )
    access_kpis[2].metric(
        "Web Records",
        f"{web_count:,}",
        f"{web_count / total_access_records * 100:.2f}%" if total_access_records else "0%"
    )
    access_kpis[3].metric(
        "Unknown Records",
        f"{unknown_count:,}",
        f"{unknown_count / total_access_records * 100:.2f}%" if total_access_records else "0%"
    )

    access_chart_left, access_chart_right = st.columns(2)

    with access_chart_left:
        fig_access_pie = px.pie(
            access_counts,
            names="Access Type",
            values="Records",
            hole=0.48,
            title="Share of Records by User Access Type",
            color="Access Type", color_discrete_map=ACCESS_TYPE_COLORS,
            category_orders={"Access Type": ["Mobile", "Web", "Unknown"]},
            hover_data=["Percentage"]
        )
        fig_access_pie.update_traces(
            textposition="inside",
            textinfo="label+percent"
        )
        fig_access_pie.update_layout(height=430)
        st.plotly_chart(fig_access_pie, use_container_width=True)

    with access_chart_right:
        fig_access_bar = px.bar(
            access_counts,
            x="Access Type",
            y="Records",
            text="Records",
            title="Mobile vs Web vs Unknown Records",
            color="Access Type", color_discrete_map=ACCESS_TYPE_COLORS,
            hover_data=["Percentage"],
            category_orders={"Access Type": ["Mobile", "Web", "Unknown"]}
        )
        fig_access_bar.update_traces(
            texttemplate="%{text:,}",
            textposition="outside"
        )
        fig_access_bar.update_layout(
            height=430,
            yaxis_title="Number of Records",
            xaxis_title="User Access Type"
        )
        st.plotly_chart(fig_access_bar, use_container_width=True)

    # Optional trend chart, shown only when a usable timestamp is available.
    if "created_at" in logs.columns:
        access_time_data = logs[["created_at", "user_access_type"]].copy()
        access_time_data["created_at"] = pd.to_datetime(
            access_time_data["created_at"], errors="coerce", utc=True
        )
        access_time_data = access_time_data.dropna(subset=["created_at"])

        if not access_time_data.empty:
            access_time_data["Date"] = access_time_data["created_at"].dt.date
            access_daily = (
                access_time_data.groupby(["Date", "user_access_type"])
                .size()
                .reset_index(name="Records")
            )
            st.subheader("📈 User Access Records Over Time")
            fig_access_trend = px.line(
                access_daily,
                x="Date",
                y="Records",
                color="user_access_type", color_discrete_map=ACCESS_TYPE_COLORS,
                markers=True,
                title="Daily Mobile, Web and Unknown Records",
                labels={
                    "Date": "Date",
                    "Records": "Number of Records",
                    "user_access_type": "User Access Type"
                },
                category_orders={
                    "user_access_type": ["Mobile", "Web", "Unknown"]
                }
            )
            fig_access_trend.update_layout(height=450)
            st.plotly_chart(fig_access_trend, use_container_width=True)

    st.subheader("🔎 Inspect Records by Access Type")
    selected_access_type = st.selectbox(
        "Choose an access type to inspect",
        ["All", "Mobile", "Web", "Unknown"],
        key="user_access_type_filter"
    )
    access_detail = logs.copy()
    if selected_access_type != "All":
        access_detail = access_detail[
            access_detail["user_access_type"] == selected_access_type
        ]

    preferred_access_columns = [
        "created_at", "user_access_type", "custom_user_agent",
        "user_agent", "event_type", "event_action", "ip_address", "user_id_id"
    ]
    access_display_columns = [
        column for column in preferred_access_columns
        if column in access_detail.columns
    ]
    if access_display_columns:
        st.caption(f"Showing {len(access_detail):,} records.")
        st.dataframe(
            access_detail[access_display_columns].head(500),
            use_container_width=True,
            hide_index=True
        )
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
            hide_index=True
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

required_log_cols = {"event_type", "event_action", "created_at"}
required_lookup_cols = {"Name", "slug_data"}
missing_log_cols = required_log_cols - set(spot_logs.columns)
missing_lookup_cols = required_lookup_cols - set(tourists.columns)

if missing_log_cols:
    st.warning(
        "Tourist-spot analytics could not run. Missing column(s) in "
        f"tourist_spot_logs.csv: {', '.join(sorted(missing_log_cols))}."
    )
elif missing_lookup_cols:
    st.warning(
        "Tourist-spot analytics could not run. The tourist lookup file needs "
        f"these column(s): {', '.join(sorted(missing_lookup_cols))}."
    )
else:
    tourist_lookup = tourists[["Name", "slug_data"]].copy()
    tourist_lookup["tourist_spot_id"] = (
        tourist_lookup["slug_data"].astype("string").str.extract(r"(\d+)", expand=False)
    )
    tourist_lookup["Name"] = tourist_lookup["Name"].astype("string").str.strip()
    tourist_lookup = (
        tourist_lookup.dropna(subset=["tourist_spot_id", "Name"])
        .drop_duplicates(subset=["tourist_spot_id"], keep="first")
    )

    def extract_tourist_spot_id(value):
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

    tourist_views = spot_logs.loc[
        spot_logs["event_type"].astype("string").str.strip().str.lower().eq("view")
    ].copy()

    tourist_views["tourist_spot_id"] = (
        tourist_views["event_action"].map(extract_tourist_spot_id).astype("string")
    )
    tourist_views["tourist_spot_id"] = (
        tourist_views["tourist_spot_id"].str.extract(r"(\d+)", expand=False)
    )
    tourist_views = tourist_views.dropna(subset=["tourist_spot_id"]).copy()
    tourist_views["created_at"] = pd.to_datetime(
        tourist_views["created_at"], errors="coerce", utc=True
    )
    tourist_views = tourist_views.dropna(subset=["created_at"]).copy()

    tourist_views = tourist_views.merge(
        tourist_lookup[["tourist_spot_id", "Name"]],
        on="tourist_spot_id",
        how="left"
    )
    tourist_views["Name"] = tourist_views["Name"].fillna(
        "Unknown tourist spot (ID " + tourist_views["tourist_spot_id"] + ")"
    )

    if tourist_views.empty:
        st.info(
            'No individual tourist-spot view records were found. Confirm that '
            'event_action contains values such as {"tourist_spot_id": "2051"}.'
        )
    else:
        tourist_views["view_date"] = tourist_views["created_at"].dt.date
        tourist_views["view_hour"] = tourist_views["created_at"].dt.hour
        tourist_views["view_day"] = tourist_views["created_at"].dt.day_name()
        tourist_views["view_time"] = tourist_views["created_at"].dt.strftime("%H:%M:%S")

        tourist_start, tourist_end = friendly_date_range(
            tourist_views, "view_date", "Tourist-spot viewing period", "tourist_views"
        )

        filtered_tourist_views = tourist_views.copy()
        if tourist_start is not None and tourist_end is not None:
            filtered_tourist_views = filtered_tourist_views[
                filtered_tourist_views["view_date"].between(tourist_start, tourist_end)
            ].copy()

        tourist_counts = (
            filtered_tourist_views.groupby(["tourist_spot_id", "Name"], dropna=False)
            .size().reset_index(name="views")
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
            str(tourist_counts.iloc[0]["Name"]) if not tourist_counts.empty else "N/A"
        )
        kpi_cols[3].metric(
            "Unique IP Addresses",
            f"{unique_viewers:,}" if unique_viewers is not None else "Not available"
        )

        top_n = st.slider(
            "Number of tourist spots to display",
            min_value=5, max_value=30, value=10, key="tourist_top_n"
        )
        top_tourist_spots = tourist_counts.head(top_n).copy()

        chart_left, chart_right = st.columns(2)
        with chart_left:
            if not top_tourist_spots.empty:
                fig_tourist_top = px.bar(
                    top_tourist_spots.sort_values("views"),
                    x="views", y="Name", orientation="h", text="views",
                    hover_data=["tourist_spot_id", "views"],
                    title=f"Top {len(top_tourist_spots)} Most Viewed Tourist Spots",
                    labels={"views": "View Events", "Name": "Tourist Spot"}
                )
                fig_tourist_top.update_traces(texttemplate="%{text:,}", textposition="outside")
                fig_tourist_top.update_layout(
                    height=max(450, 32 * len(top_tourist_spots)),
                    yaxis_title="Tourist Spot", xaxis_title="Number of Views"
                )
                st.plotly_chart(fig_tourist_top, use_container_width=True)

        with chart_right:
            if not top_tourist_spots.empty:
                fig_tourist_share = px.pie(
                    top_tourist_spots, names="Name", values="views", hole=0.45,
                    title="View Share Among Top Tourist Spots"
                )
                fig_tourist_share.update_layout(height=500)
                st.plotly_chart(fig_tourist_share, use_container_width=True)

        st.subheader("📅 Tourist-Spot Views Over Time")
        tourist_time_mode = st.selectbox(
            "Tourist-spot time analysis",
            ["Daily", "Hourly", "Day of Week"],
            key="tourist_time_mode"
        )

        if tourist_time_mode == "Daily":
            time_data = filtered_tourist_views.groupby("view_date").size().reset_index(name="views")
            time_data["view_date"] = pd.to_datetime(time_data["view_date"])
            fig_tourist_time = px.line(
                time_data, x="view_date", y="views", markers=True,
                title="Tourist-Spot Views by Date",
                labels={"view_date": "Date", "views": "View Events"}
            )
        elif tourist_time_mode == "Hourly":
            time_data = filtered_tourist_views.groupby("view_hour").size().reset_index(name="views")
            time_data["hour_label"] = time_data["view_hour"].map(lambda hour: f"{int(hour):02d}:00")
            fig_tourist_time = px.bar(
                time_data, x="hour_label", y="views", text="views",
                title="Tourist-Spot Views by Hour",
                labels={"hour_label": "Hour of Day", "views": "View Events"}
            )
            fig_tourist_time.update_traces(texttemplate="%{text:,}", textposition="outside")
        else:
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            time_data = (
                filtered_tourist_views.groupby("view_day").size()
                .reindex(day_order, fill_value=0).rename("views").reset_index()
            )
            time_data.columns = ["view_day", "views"]
            fig_tourist_time = px.bar(
                time_data, x="view_day", y="views", text="views",
                title="Tourist-Spot Views by Day of Week",
                labels={"view_day": "Day", "views": "View Events"}
            )
            fig_tourist_time.update_traces(texttemplate="%{text:,}", textposition="outside")

        fig_tourist_time.update_layout(height=450)
        st.plotly_chart(fig_tourist_time, use_container_width=True)

        st.subheader("📈 Popular Tourist Spots Over Time")
        trend_spots = tourist_counts.head(5)["tourist_spot_id"].tolist()
        tourist_trend_data = filtered_tourist_views[
            filtered_tourist_views["tourist_spot_id"].isin(trend_spots)
        ].copy()

        if not tourist_trend_data.empty:
            tourist_trend_daily = (
                tourist_trend_data.groupby(["view_date", "Name"])
                .size().reset_index(name="views")
            )
            tourist_trend_daily["view_date"] = pd.to_datetime(tourist_trend_daily["view_date"])
            fig_tourist_trend = px.line(
                tourist_trend_daily, x="view_date", y="views", color="Name",
                markers=True, title="Daily Views for the Top Five Tourist Spots",
                labels={"view_date": "Date", "views": "View Events", "Name": "Tourist Spot"}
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
                    labels={"user_location": "Recorded Location", "views": "View Events"}
                )
                fig_locations.update_layout(height=450)
                st.plotly_chart(fig_locations, use_container_width=True)

        with st.expander("View tourist-spot lookup and detailed view records"):
            st.markdown("**Tourist-spot view counts**")
            st.dataframe(
                tourist_counts.rename(columns={
                    "tourist_spot_id": "Tourist Spot ID",
                    "Name": "Tourist Spot",
                    "views": "View Events"
                }),
                use_container_width=True, hide_index=True
            )
            st.markdown("**Individual view records**")
            record_cols = [
                col for col in [
                    "created_at", "tourist_spot_id", "Name", "event_type",
                    "event_action", "ip_address", "user_location", "user_id_id"
                ] if col in filtered_tourist_views.columns
            ]
            st.dataframe(
                filtered_tourist_views[record_cols].sort_values("created_at", ascending=False),
                use_container_width=True, hide_index=True
            )


# ============================================================
# MOST VIEWED RESTAURANTS
# ============================================================

# Keep the selected reporting window available to every downstream analysis.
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

    filtered_views = restaurant_views_data.copy()
    if start_date is not None and end_date is not None:
        filtered_views = filtered_views[
            filtered_views["view_date"].between(start_date, end_date)
        ].copy()

    if filtered_views.empty:
        st.info("No restaurant views are available for the selected date range.")
    else:
        number_of_restaurants = st.slider(
            "Number of restaurants to display",
            min_value=5, max_value=30, value=10, key="restaurant_top_n"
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
            labels={"views": "Number of Views", "Name": "Restaurant"}
        )
        fig.update_traces(texttemplate="%{text:,}", textposition="outside")
        fig.update_layout(height=600, xaxis_title="Number of Views", yaxis_title="Restaurant")
        st.plotly_chart(fig, use_container_width=True)

        # ========================================================
        # RESTAURANT VIEWS OVER TIME
        # ========================================================

        st.divider()
        st.header("📅 Restaurant Views Over Time")
        st.write(
            "Track when customers viewed restaurants and identify periods "
            "of high restaurant discovery activity."
        )

        time_granularity = st.selectbox(
            "Select time analysis",
            ["Daily", "Hourly", "Day of Week"],
            key="restaurant_time_granularity"
        )

        if time_granularity == "Daily":
            daily_views = filtered_views.groupby("view_date").size().reset_index(name="views")
            daily_views["view_date"] = pd.to_datetime(daily_views["view_date"])
            fig_time = px.line(
                daily_views, x="view_date", y="views", markers=True,
                title="Restaurant Views by Date",
                labels={"view_date": "Date", "views": "Number of Restaurant Views"}
            )
            fig_time.update_layout(height=500)
            st.plotly_chart(fig_time, use_container_width=True)

        elif time_granularity == "Hourly":
            hourly_views = filtered_views.groupby("view_hour").size().reset_index(name="views")
            hourly_views["hour_label"] = hourly_views["view_hour"].map(lambda hour: f"{int(hour):02d}:00")
            fig_time = px.bar(
                hourly_views, x="hour_label", y="views", text="views",
                title="Restaurant Views by Hour of Day",
                labels={"hour_label": "Time of Day", "views": "Number of Restaurant Views"}
            )
            fig_time.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_time.update_layout(height=500)
            st.plotly_chart(fig_time, use_container_width=True)

        else:
            day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            weekday_views = (
                filtered_views.groupby("view_day").size()
                .reindex(day_order, fill_value=0).rename("views").reset_index()
            )
            weekday_views.columns = ["view_day", "views"]
            fig_time = px.bar(
                weekday_views, x="view_day", y="views", text="views",
                title="Restaurant Views by Day of Week",
                labels={"view_day": "Day", "views": "Number of Restaurant Views"}
            )
            fig_time.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_time.update_layout(height=500)
            st.plotly_chart(fig_time, use_container_width=True)

        # ========================================================
        # TOP RESTAURANTS OVER TIME
        # ========================================================

        st.divider()
        st.header("📈 Most Viewed Restaurants Over Time")
        st.write("Compare how the most viewed restaurants perform over the selected period.")

        top_codes = top_restaurants["restaurant_code"].tolist()
        top_restaurant_trend = filtered_views[
            filtered_views["restaurant_code"].isin(top_codes)
        ].copy()

        restaurant_daily = (
            top_restaurant_trend.groupby(["view_date", "Name"])
            .size().reset_index(name="views")
        )

        if not restaurant_daily.empty:
            restaurant_daily["view_date"] = pd.to_datetime(restaurant_daily["view_date"])
            fig_restaurant_trend = px.line(
                restaurant_daily, x="view_date", y="views", color="Name",
                markers=True, title="Restaurant View Trends Over Time",
                labels={"view_date": "Date", "views": "Number of Views", "Name": "Restaurant"}
            )
            fig_restaurant_trend.update_layout(height=600)
            st.plotly_chart(fig_restaurant_trend, use_container_width=True)

        # ========================================================
        # RESTAURANT VIEW RECORDS
        # ========================================================

        st.divider()
        st.header("📋 Restaurant View Records")
        st.write(
            "Detailed restaurant-view records including restaurant name, "
            "restaurant code, viewing date and viewing time."
        )

        display_columns = [
            col for col in [
                "restaurant_code", "Name", "created_at", "view_date",
                "view_hour", "view_day", "event_type"
            ] if col in filtered_views.columns
        ]
        st.dataframe(
            filtered_views[display_columns].sort_values("created_at", ascending=False),
            use_container_width=True,
            hide_index=True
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

if "event_type" in logs.columns:
    event_counts_data = logs.copy()
    if "created_at" in event_counts_data.columns:
        event_counts_data["created_at"] = pd.to_datetime(
            event_counts_data["created_at"], errors="coerce", utc=True
        )
        if start_date is not None and end_date is not None:
            event_counts_data = event_counts_data[
                event_counts_data["created_at"].dt.date.between(start_date, end_date)
            ].copy()

    event_counts_data["_event_type_clean"] = (
        event_counts_data["event_type"].astype("string").str.strip().str.lower()
    )
    view_records = event_counts_data[
        event_counts_data["_event_type_clean"].eq("view")
    ].copy()
    search_records = event_counts_data[
        event_counts_data["_event_type_clean"].eq("search")
    ].copy()

    view_search_tabs = st.tabs(["👁️ View Records", "🔎 Search Records", "📈 View vs Search"])
    with view_search_tabs[0]:
        st.metric("Total View Records", f"{len(view_records):,}")
        st.caption(
            f"Reporting period: {start_date.strftime('%d/%m/%Y') if start_date else 'All available dates'}"
            f" – {end_date.strftime('%d/%m/%Y') if end_date else 'All available dates'}"
        )
        if not view_records.empty and "created_at" in view_records.columns:
            view_daily = (
                view_records.dropna(subset=["created_at"])
                .assign(Date=lambda frame: frame["created_at"].dt.date)
                .groupby("Date").size().reset_index(name="View Records")
            )
            if not view_daily.empty:
                view_daily["Date"] = pd.to_datetime(view_daily["Date"])
                fig_view_records = px.line(
                    view_daily, x="Date", y="View Records", markers=True,
                    title="View Records Over Time"
                )
                fig_view_records.update_layout(height=400)
                st.plotly_chart(fig_view_records, use_container_width=True)

    with view_search_tabs[1]:
        st.metric("Total Search Records", f"{len(search_records):,}")
        st.caption(
            f"Reporting period: {start_date.strftime('%d/%m/%Y') if start_date else 'All available dates'}"
            f" – {end_date.strftime('%d/%m/%Y') if end_date else 'All available dates'}"
        )
        if not search_records.empty and "created_at" in search_records.columns:
            search_daily = (
                search_records.dropna(subset=["created_at"])
                .assign(Date=lambda frame: frame["created_at"].dt.date)
                .groupby("Date").size().reset_index(name="Search Records")
            )
            if not search_daily.empty:
                search_daily["Date"] = pd.to_datetime(search_daily["Date"])
                fig_search_records = px.line(
                    search_daily, x="Date", y="Search Records", markers=True,
                    title="Search Records Over Time"
                )
                fig_search_records.update_layout(height=400)
                st.plotly_chart(fig_search_records, use_container_width=True)

    with view_search_tabs[2]:
        comparison = pd.DataFrame({
            "Event Type": ["View", "Search"],
            "Records": [len(view_records), len(search_records)]
        })
        total_view_search = len(view_records) + len(search_records)
        comparison["Share (%)"] = (
            comparison["Records"] / total_view_search * 100
            if total_view_search else 0
        )
        metric_cols = st.columns(3)
        metric_cols[0].metric("View Records", f"{len(view_records):,}")
        metric_cols[1].metric("Search Records", f"{len(search_records):,}")
        metric_cols[2].metric(
            "View-to-Search Record Ratio",
            f"{len(view_records) / len(search_records):.2f}:1"
            if len(search_records) else "N/A"
        )
        fig_view_search = px.bar(
            comparison, x="Event Type", y="Records", color="Event Type",
            text="Records", title="View Events Compared with Search Events",
            color_discrete_map={"View": "#0866C6", "Search": "#80C7F7"}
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

# Reuse the recorded classification, or derive it from available user-agent data.
logs_for_advanced = logs.copy()
if "created_at" in logs_for_advanced.columns:
    logs_for_advanced["created_at"] = pd.to_datetime(
        logs_for_advanced["created_at"], errors="coerce", utc=True
    )
    # Each advanced analysis applies its own date range below, using the
    # dates available in its own event subset.

if "user_access_type" not in logs_for_advanced.columns:
    def _derive_access(row):
        custom_ua = _clean_text(row.get("custom_user_agent", "")).lower()
        standard_ua = _clean_text(row.get("user_agent", "")).lower()
        combined = f"{custom_ua} {standard_ua}"
        if re.search(r"android|iphone|ipad|ipod|ios|mobile|dart/.*dart:io", combined):
            return "Mobile"
        if re.search(r"windows|macintosh|mac os|linux|x11|cros|chrome os|browser", combined):
            return "Web"
        return "Unknown"
    logs_for_advanced["user_access_type"] = logs_for_advanced.apply(_derive_access, axis=1)
else:
    logs_for_advanced["user_access_type"] = (
        logs_for_advanced["user_access_type"].astype("string").str.strip().str.title()
    )
    logs_for_advanced["user_access_type"] = logs_for_advanced["user_access_type"].where(
        logs_for_advanced["user_access_type"].isin(["Mobile", "Web"]), "Unknown"
    )

if {"event_type", "event_action"}.issubset(logs_for_advanced.columns):
    logs_for_advanced["_action"] = logs_for_advanced["event_action"].map(_safe_action_dict)
    logs_for_advanced["_restaurant_id"] = logs_for_advanced["_action"].map(
        lambda item: _normalise_identifier(item.get("restaurant_id"))
    )
    restaurant_event_views = logs_for_advanced[
        logs_for_advanced["event_type"].astype("string").str.strip().str.lower().eq("view")
        & logs_for_advanced["_restaurant_id"].notna()
    ].copy()
else:
    restaurant_event_views = pd.DataFrame()

if not restaurant_event_views.empty:
    # Build a restaurant ID-to-name lookup from the matched view data.
    restaurant_name_lookup = {}
    if {"restaurant_code", "Name"}.issubset(restaurant_views_data.columns):
        lookup_source = restaurant_views_data[["restaurant_code", "Name"]].dropna().drop_duplicates()
        for _, lookup_row in lookup_source.iterrows():
            key = _normalise_identifier(lookup_row["restaurant_code"])
            if key and key not in restaurant_name_lookup:
                restaurant_name_lookup[key] = _clean_text(lookup_row["Name"])

    # Supplement the lookup using the restaurant master file when its columns are recognisable.
    if not restaurants.empty:
        id_candidates = ["restaurant_id", "id", "restaurant_code", "code"]
        name_candidates = ["Name", "name", "restaurant_name", "title"]
        id_col = next((c for c in id_candidates if c in restaurants.columns), None)
        name_col = next((c for c in name_candidates if c in restaurants.columns), None)
        if id_col and name_col:
            for _, lookup_row in restaurants[[id_col, name_col]].dropna().drop_duplicates().iterrows():
                key = _normalise_identifier(lookup_row[id_col])
                if key and key not in restaurant_name_lookup:
                    restaurant_name_lookup[key] = _clean_text(lookup_row[name_col])

    restaurant_event_views["Restaurant ID"] = restaurant_event_views["_restaurant_id"]
    restaurant_event_views["Restaurant"] = restaurant_event_views["_restaurant_id"].map(
        restaurant_name_lookup
    ).fillna(
        "Unmatched restaurant (ID " + restaurant_event_views["_restaurant_id"].astype(str) + ")"
    )
    restaurant_event_views["Access Type"] = restaurant_event_views["user_access_type"]
    restaurant_event_views["created_at"] = pd.to_datetime(
        restaurant_event_views.get("created_at"), errors="coerce", utc=True
    )
    restaurant_event_views = restaurant_event_views.dropna(subset=["created_at"]).copy()
    restaurant_event_views["View Date"] = restaurant_event_views["created_at"].dt.date

    discovery_start, discovery_end = friendly_date_range(
        restaurant_event_views, "View Date",
        "Restaurant discovery analysis period", "restaurant_device_dates"
    )
    if discovery_start is not None and discovery_end is not None:
        restaurant_event_views = restaurant_event_views[
            restaurant_event_views["View Date"].between(discovery_start, discovery_end)
        ].copy()

    if restaurant_event_views.empty:
        st.info("No restaurant view events are available for the selected date range.")
    else:
        device_summary = (
            restaurant_event_views.groupby("Access Type")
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
        total_device_unique = int(restaurant_event_views["Restaurant ID"].nunique())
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
                category_orders={"Access Type": ["Mobile", "Web", "Unknown"]}
            )
            fig_device_share.update_traces(textposition="inside", textinfo="label+percent")
            fig_device_share.update_layout(height=430)
            st.plotly_chart(fig_device_share, use_container_width=True)
        with device_right:
            fig_device_unique = px.bar(
                device_summary, x="Access Type", y="Unique Restaurants",
                color="Access Type", color_discrete_map=ACCESS_TYPE_COLORS, text="Unique Restaurants",
                category_orders={"Access Type": ["Mobile", "Web", "Unknown"]},
                title="Unique Restaurants Discovered by Device"
            )
            fig_device_unique.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_device_unique.update_layout(height=430, showlegend=False)
            st.plotly_chart(fig_device_unique, use_container_width=True)

        device_restaurant_rank = (
            restaurant_event_views.groupby(["Restaurant ID", "Restaurant", "Access Type"])
            .size().reset_index(name="Views")
        )

        # Rank restaurants by their combined views across Mobile, Web and Unknown.
        # This prevents the chart's display order from being determined by whichever
        # device category happens to appear first in the underlying data.
        device_pivot = device_restaurant_rank.pivot_table(
            index=["Restaurant ID", "Restaurant"], columns="Access Type",
            values="Views", aggfunc="sum", fill_value=0
        ).reset_index()
        for access_type in ["Mobile", "Web", "Unknown"]:
            if access_type not in device_pivot.columns:
                device_pivot[access_type] = 0
        device_pivot["Total Views"] = device_pivot[["Mobile", "Web", "Unknown"]].sum(axis=1)
        device_pivot = device_pivot.sort_values(
            ["Total Views", "Restaurant"], ascending=[False, True]
        )
        top_device_pivot = device_pivot.head(10).copy()
        top_restaurant_order = top_device_pivot["Restaurant"].astype(str).tolist()
        top_device_restaurants = top_device_pivot.melt(
            id_vars=["Restaurant ID", "Restaurant", "Total Views"],
            value_vars=["Mobile", "Web", "Unknown"],
            var_name="Access Type", value_name="Views"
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
                hover_data={"Restaurant ID": True, "Total Views": ":,", "Views": ":,", "Restaurant": False}
            )
            fig_device_top.update_layout(height=650, yaxis_title="Restaurant")
            fig_device_top.update_yaxes(
                categoryorder="array", categoryarray=top_restaurant_order, autorange="reversed"
            )
            fig_device_top.update_xaxes(title="Restaurant View Events", rangemode="tozero")
            st.plotly_chart(fig_device_top, use_container_width=True)

        with st.expander("View restaurant-by-device summary"):
            summary_columns = ["Restaurant ID", "Restaurant", "Mobile", "Web", "Unknown", "Total Views"]
            st.dataframe(
                device_pivot[summary_columns], use_container_width=True, hide_index=True
            )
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

search_events = pd.DataFrame()
if {"event_type", "event_action"}.issubset(logs_for_advanced.columns):
    search_events = logs_for_advanced[
        logs_for_advanced["event_type"].astype("string").str.strip().str.lower().eq("search")
    ].copy()

if not search_events.empty:
    search_events["_action"] = search_events["event_action"].map(_safe_action_dict)
    keyword_fields = ["search", "keyword", "query", "q", "search_term", "keyword_search", "term"]
    def _extract_keyword(action):
        for field in keyword_fields:
            value = action.get(field)
            if isinstance(value, (str, int, float)) and not pd.isna(value):
                value = str(value).strip()
                if value and value.lower() not in {"nan", "none", "null"}:
                    return value
        return ""

    search_events["Keyword"] = search_events["_action"].map(_extract_keyword)
    search_events["Access Type"] = search_events["user_access_type"]
    search_events["created_at"] = pd.to_datetime(
        search_events.get("created_at"), errors="coerce", utc=True
    )
    search_events["Search Date"] = search_events["created_at"].dt.date
    search_start, search_end = friendly_date_range(
        search_events, "Search Date",
        "Search behaviour analysis period", "search_intelligence_dates"
    )
    if search_start is not None and search_end is not None:
        search_events = search_events[
            search_events["Search Date"].between(search_start, search_end)
        ].copy()

    keyword_events = search_events[search_events["Keyword"].ne("")].copy()

    # Search-target analytics are still useful when the application logs a search
    # request but does not store the text typed by the user.
    search_events["Search Target"] = search_events["_action"].map(
        lambda action: _clean_text(action.get("target")) or "Not recorded"
    )

    search_kpis = st.columns(4)
    search_kpis[0].metric("Search Events", f"{len(search_events):,}")
    search_kpis[1].metric("Searches With Recorded Keywords", f"{len(keyword_events):,}")
    search_kpis[2].metric(
        "Distinct Search Keywords",
        f"{keyword_events['Keyword'].str.lower().nunique():,}" if not keyword_events.empty else "0"
    )
    search_kpis[3].metric(
        "Search Targets Recorded",
        f"{search_events['Search Target'].nunique():,}"
    )

    if not keyword_events.empty:
        keyword_events["Keyword Display"] = keyword_events["Keyword"].str.strip()
        keyword_counts = (
            keyword_events.groupby("Keyword Display").size()
            .reset_index(name="Searches").sort_values("Searches", ascending=False)
        )
        keyword_counts["Share"] = keyword_counts["Searches"] / keyword_counts["Searches"].sum() * 100
        keyword_top_n = st.slider(
            "Number of search keywords to display", 5, 30, 15,
            key="advanced_keyword_top_n"
        )
        keyword_left, keyword_right = st.columns(2)
        with keyword_left:
            fig_keywords = px.bar(
                keyword_counts.head(keyword_top_n).sort_values("Searches"),
                x="Searches", y="Keyword Display", orientation="h",
                text="Searches", title=f"Top {keyword_top_n} Search Keywords"
            )
            fig_keywords.update_traces(texttemplate="%{text:,}", textposition="outside")
            fig_keywords.update_layout(height=600, yaxis_title="Search Keyword")
            st.plotly_chart(fig_keywords, use_container_width=True)
        with keyword_right:
            keyword_device = (
                keyword_events.groupby(["Keyword Display", "Access Type"])
                .size().reset_index(name="Searches")
            )
            popular_keywords = keyword_counts.head(12)["Keyword Display"].tolist()
            keyword_device = keyword_device[
                keyword_device["Keyword Display"].isin(popular_keywords)
            ]
            fig_keyword_device = px.bar(
                keyword_device, x="Keyword Display", y="Searches",
                color="Access Type", color_discrete_map=ACCESS_TYPE_COLORS, barmode="group",
                title="Search Keyword Preference by Device"
            )
            fig_keyword_device.update_layout(height=600, xaxis_tickangle=-35)
            st.plotly_chart(fig_keyword_device, use_container_width=True)

        if keyword_events["created_at"].notna().any():
            keyword_events["Search Date"] = keyword_events["created_at"].dt.date
            keyword_trend = (
                keyword_events.dropna(subset=["Search Date"])
                .groupby("Search Date").size().reset_index(name="Searches")
            )
            if not keyword_trend.empty:
                fig_keyword_trend = px.line(
                    keyword_trend, x="Search Date", y="Searches", markers=True,
                    title="Recorded Keyword Searches Over Time"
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
            search_events["Search Target"].value_counts()
            .rename_axis("Search Target").reset_index(name="Search Events")
        )
        fig_targets = px.bar(
            target_counts.sort_values("Search Events"),
            x="Search Events", y="Search Target", orientation="h",
            text="Search Events", title="Search Activity by Recorded Target"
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
    engagement = restaurant_event_views.copy()

    # Use account ID where present; otherwise use IP as an anonymous identifier.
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
    engagement["Viewer Identifier"] = account_values.fillna(ip_values)
    engagement["Viewer Identifier"] = engagement["Viewer Identifier"].fillna(
        "Unidentified event"
    )

    restaurant_engagement = (
        engagement.groupby(["Restaurant ID", "Restaurant"], dropna=False)
        .agg(
            Views=("Restaurant ID", "size"),
            **{
                "Distinct User/IP Identifiers": ("Viewer Identifier", "nunique"),
                "Mobile Views": ("Access Type", lambda values: int(values.eq("Mobile").sum())),
                "Web Views": ("Access Type", lambda values: int(values.eq("Web").sum())),
                "Unknown Device Views": ("Access Type", lambda values: int(values.eq("Unknown").sum())),
            }
        )
        .reset_index()
    )
    for required_device_column in ["Mobile Views", "Web Views", "Unknown Device Views"]:
        if required_device_column not in restaurant_engagement.columns:
            restaurant_engagement[required_device_column] = 0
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
        f"{engagement['Viewer Identifier'].nunique():,}"
    )
    engagement_kpis[3].metric(
        "Highest Views per Identifier",
        f"{restaurant_engagement['Views per Identifier'].max():.2f}"
        if restaurant_engagement["Views per Identifier"].notna().any() else "N/A"
    )

    engagement_top_n = st.slider(
        "Number of restaurants in engagement ranking", 5, 30, 15,
        key="engagement_top_n"
    )
    engagement_top = restaurant_engagement.head(engagement_top_n).copy()

    engagement_left, engagement_right = st.columns(2)
    with engagement_left:
        fig_reach = px.bar(
            engagement_top.sort_values("Views"),
            x="Views", y="Restaurant", orientation="h",
            title=f"Top {engagement_top_n} Restaurants by Total Views",
            hover_data=["Distinct User/IP Identifiers", "Views per Identifier", "View Share (%)"]
        )
        fig_reach.update_layout(height=650)
        st.plotly_chart(fig_reach, use_container_width=True)
    with engagement_right:
        fig_reach_scatter = px.scatter(
            restaurant_engagement,
            x="Distinct User/IP Identifiers", y="Views",
            size="Views", hover_name="Restaurant",
            hover_data=["Restaurant ID", "Views per Identifier", "View Share (%)"],
            title="Restaurant Reach vs Repeat Viewing"
        )
        fig_reach_scatter.update_layout(height=650)
        st.plotly_chart(fig_reach_scatter, use_container_width=True)

    st.subheader("Device Mix for the Most Viewed Restaurants")
    # Build the chart data explicitly instead of DataFrame.melt. This avoids
    # failures when an upstream CSV/schema variation omits an expected column.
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
        title="Mobile, Web and Unknown Views by Restaurant"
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
                "Views per Identifier": 2, "View Share (%)": 2
            }),
            use_container_width=True, hide_index=True
        )
else:
    st.info(
        "Restaurant engagement analysis requires restaurant view events with "
        "`restaurant_id` values in `event_action`."
    )
