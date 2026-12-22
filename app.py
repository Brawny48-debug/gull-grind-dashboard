import pandas as pd
import streamlit as st

st.set_page_config(page_title="Gull & Grind sales", layout="wide")


# --- Load the data ---
@st.cache_data
def load_sales():
    sales = pd.read_csv("data/gull_grind_daily_sales.csv", parse_dates=["date"])
    # Remember which temperatures were missing, for the About the data tab
    sales["temp_missing"] = sales["temp_high_c"].isna()
    # Weather is the same at every store, so fill in one list of daily highs.
    # A missing high becomes the average of the day before and the day after.
    daily_high = sales.drop_duplicates("date").set_index("date")["temp_high_c"].interpolate()
    sales["temp_high_c"] = sales["date"].map(daily_high)
    return sales


sales = load_sales()
store_info = pd.read_csv("data/gull_grind_stores.csv")

st.title("Gull & Grind sales dashboard")
# --- Sidebar controls ---
all_stores = list(sales["store_name"].unique())

st.sidebar.header("Choose what to see")
stores = st.sidebar.multiselect("Stores", all_stores, default=all_stores)

dates = st.sidebar.date_input(
    "Dates (first and last day)",
    value=(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")),
    min_value=pd.Timestamp("2022-01-01"),
    max_value=pd.Timestamp("2025-12-31"),
)

MEASURES = {
    "Total sales": "total_sales",
    "Customers": "customers",
    "Coffee sales": "coffee_sales",
    "Ice-cream sales": "ice_cream_sales",
    "Food sales": "food_sales",
}
measure = st.sidebar.selectbox("Measure", list(MEASURES))
column = MEASURES[measure]

# --- Stop politely if a choice is missing ---
if not stores or len(dates) < 2:
    st.info("Choose at least one store, and a first and last day, in the sidebar.")
    st.stop()

# --- Keep only the rows the user asked for ---
start = pd.Timestamp(dates[0])
end = pd.Timestamp(dates[1])
chosen = sales.loc[
    sales["store_name"].isin(stores) & sales["date"].between(start, end)
]

# --- The same stores and dates, one year earlier ---
one_year = pd.DateOffset(years=1)
year_before = sales.loc[
    sales["store_name"].isin(stores)
    & sales["date"].between(start - one_year, end - one_year)
]


def summarise(days):
    """The four headline numbers, using open days with recorded sales."""
    days = days.loc[(days["open"] == 1) & days["total_sales"].notna()]
    if days.empty:
        return None
    total = days["total_sales"].sum()
    customers = days["customers"].sum()
    hours = days["staff_hours"].sum()
    return {
        "Total sales ($)": round(total),
        "Customers": round(customers),
        "Sales per customer ($)": round(total / customers, 2),
        "Customers per staff hour": round(customers / hours, 1),
    }


# --- Tabs ---
overview, trends, patterns, weather, efficiency, forecast, about = st.tabs([
    "Overview", "Trends", "Busy and quiet times", "Weather",
    "Efficiency", "2026 forecast", "About the data",
])

with overview:
    st.header("How are the stores doing?")
    now = summarise(chosen)
    before = summarise(year_before)

    if now is None:
        st.info("The chosen stores were closed on all of these dates.")
    else:
        boxes = st.columns(4)
        for box, name in zip(boxes, now):
            if before is None:
                box.metric(name, f"{now[name]:,}")
            else:
                change = (now[name] / before[name] - 1) * 100
                box.metric(name, f"{now[name]:,}", f"{change:+.1f}% vs a year earlier")
        if before is None:
            st.caption("There are no sales a year earlier to compare with.")


    # Niagara Falls opened on 17 May 2024, so it had no full year to compare with.
    falls = "Niagara Falls Clifton Hill"
    falls_opened = pd.Timestamp("2024-05-17")
    if falls in stores and before is not None and start - one_year < falls_opened:
        st.info(
            f"{falls} only opened on 17 May 2024, so it was not open for the whole "
            "year-earlier period. The changes above look stronger than they really are."
        )

    # Total for each store, now and a year earlier
    st.subheader(f"{measure} by store")
    by_store = pd.DataFrame({
        "A year earlier": year_before.groupby("store_name")[column].sum(),
        "Chosen period": chosen.groupby("store_name")[column].sum(),
    })
    unit = "Customers (number)" if measure == "Customers" else f"{measure} ($)"
    st.bar_chart(by_store, horizontal=True, stack=False, x_label="Store", y_label=unit,
                 color=["#b8bec7", "#257de0"], height=400)
    st.caption("How to read it: blue is your chosen period and grey is a year earlier. "
               "A longer bar means a higher total.")

    # Map: a bigger circle means a higher total
    st.subheader(f"Where the stores are, sized by {measure.lower()}")
    totals = chosen.groupby("store_name", as_index=False)[column].sum()
    places = store_info.merge(totals, on="store_name")
    biggest = max(places[column].max(), 1)
    places["circle"] = 200 + 1000 * places[column] / biggest
    st.map(places, latitude="latitude", longitude="longitude", size="circle", zoom=9)
    st.caption("How to read it: each circle is a store, and a bigger circle "
               "means a higher total in the chosen period.")

with trends:
    st.header("How have the stores moved over time?")
    step = st.radio("Add up by", ["Day", "Week", "Month"], index=1, horizontal=True)

    # One row per day, one column per store
    daily = chosen.pivot(index="date", columns="store_name", values=column)
    daily = daily.rename_axis(index="Date", columns=None)

    if step == "Day":
        over_time = daily
    elif step == "Week":
        over_time = daily.resample("W-MON", label="left", closed="left").sum(min_count=1)
    else:
        over_time = daily.resample("MS").sum(min_count=1)

    st.subheader(f"{measure} per {step.lower()}, by store")
    st.line_chart(over_time, x_label="Date", y_label=unit, height=450)
    st.caption("How to read it: each line is one store, and zero means the store was closed. "
               "The first and last points can be low if your dates cut a week or month short.")

    with st.expander("See the numbers"):
        st.dataframe(over_time.round(0))

# --- Open days with recorded sales: the only days that belong in an average ---
open_days = chosen.loc[(chosen["open"] == 1) & chosen["total_sales"].notna()].copy()
open_days["Day of week"] = open_days["date"].dt.day_name()
open_days["Month"] = open_days["date"].dt.month_name()
open_days["Holiday"] = open_days["holiday"].fillna("Ordinary day")
open_days["Festival"] = open_days["event"].fillna("Ordinary day")
open_days["Brock session"] = open_days["brock_session"].str.replace("_", " ").str.capitalize()

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
with patterns:
    st.header("When are we busy, and when are we quiet?")
    view = st.radio(
        "Compare by",
        ["Day of week", "Month", "Holiday", "Festival", "Brock session"],
        horizontal=True,
    )

    if open_days.empty:
        st.info("The chosen stores were closed on all of these dates.")
    else:
        averages = open_days.pivot_table(
            index=view, columns="store_name", values=column, aggfunc="mean"
        )
        averages = averages.rename_axis(columns=None)

        # Put days and months in calendar order, not alphabetical order
        if view == "Day of week":
            averages = averages.reindex([day for day in WEEKDAYS if day in averages.index])
        if view == "Month":
            averages = averages.reindex([month for month in MONTHS if month in averages.index])

        st.subheader(f"Average {measure.lower()} per open day, by {view.lower()}")
        st.bar_chart(averages, stack=False, sort=False, x_label=view,
                     y_label=f"Average per open day: {unit}", height=450)
        st.caption("How to read it: a taller bar means a busier average day. "
                   "Closed days are left out, because a closed day is not a slow day. "
                   "In the table, None means the store had no open days of that kind.")
        if view in ["Holiday", "Festival"]:
            st.info("One year has very few of these days. For a fairer picture, "
                    "set the dates to 2022-01-01 to 2025-12-31.")

        st.dataframe(averages.round(0))

@st.cache_data
def load_sales():
    sales = pd.read_csv("data/gull_grind_daily_sales.csv", parse_dates=["date"])
    # Remember which temperatures were missing, for the About the data tab
    sales["temp_missing"] = sales["temp_high_c"].isna()
    # Weather is the same at every store, so fill in one list of daily highs.
    # A missing high becomes the average of the day before and the day after.
    daily_high = sales.drop_duplicates("date").set_index("date")["temp_high_c"].interpolate()
    sales["temp_high_c"] = sales["date"].map(daily_high)
    return sales

def percent_difference(days, is_special, keys):
    """Compare special days with other days that share the same keys, such as month."""
    columns = list(MEASURES.values())
    special = days.loc[is_special].groupby(["store_name"] + keys)[columns].mean()
    usual = days.loc[~is_special].groupby(["store_name"] + keys)[columns].mean()
    difference = (special / usual - 1) * 100
    difference = difference.groupby("store_name").mean().dropna()
    difference.columns = list(MEASURES)
    return difference.rename_axis("Store")

with weather:
    st.header("How much does the weather matter?")
    low, high = st.slider("Only use days with a high between (°C)", -15, 35, (-15, 35))
    days = open_days.loc[open_days["temp_high_c"].between(low, high)].copy()

    if days.empty:
        st.info("No open days match. Widen the temperature range or the dates.")
    else:
        # Scatter chart, one store at a time
        store = st.selectbox("Store to look at", stores)
        days["Day type"] = "Dry"
        days.loc[days["precip_mm"] >= 1, "Day type"] = "Rain or snow"
        st.subheader(f"{measure} and temperature: {store}")
        st.scatter_chart(
            days.loc[days["store_name"] == store],
            x="temp_high_c", y=column, color="Day type",
            x_label="Daily high (°C)", y_label=unit, height=450,
        )
        st.caption("How to read it: each dot is one open day. If the dots climb to the right, "
                   "this store sells more on warm days.")
        if store == "Brock University Campus":
            st.caption("Brock is quieter on warm days because students leave for the summer, "
                       "not because of the heat.")

        # Rainy days against dry days in the same month
        rain = percent_difference(days, days["precip_mm"] >= 1, ["Month"])
        st.subheader(f"{measure} on rainy days, compared with dry days")
        st.bar_chart(rain[measure], x_label="Store", y_label="Difference from dry days (%)")
        st.caption("How to read it: -20 means the store sells 20% less on days with at least "
                   "1 mm of rain or snow than on dry days in the same month.")

        # Which products depend on warm weather?
        usual_high = days.groupby("Month")["temp_high_c"].transform("mean")
        warm = percent_difference(days, days["temp_high_c"] > usual_high, ["Month"])
        st.subheader("Warmer-than-usual days, by product")
        st.dataframe(warm.style.format("{:+.0f}%"))
        st.caption("How to read it: +20% means days warmer than the month's average sell "
                   "20% more than the cooler days of that month.")

with efficiency:
    st.header("Are we running efficiently?")

    if open_days.empty:
        st.info("The chosen stores were closed on all of these dates.")
    else:
        # Add up each month first, then divide the totals
        month_start = open_days["date"].dt.to_period("M").dt.to_timestamp()
        monthly = open_days.groupby([month_start, "store_name"])[
            ["total_sales", "customers", "staff_hours"]
        ].sum()
        per_customer = (monthly["total_sales"] / monthly["customers"]).unstack()
        per_hour = (monthly["customers"] / monthly["staff_hours"]).unstack()

        st.subheader("Sales per customer, by month")
        st.line_chart(per_customer.asfreq("MS"), x_label="Month",
                      y_label="Sales per customer ($)", height=400)
        st.caption("How to read it: a higher line means each customer spends more. "
                   "Summer rises because of ice cream.")

        st.subheader("Customers per staff hour, by month")
        st.line_chart(per_hour.asfreq("MS"), x_label="Month",
                      y_label="Customers per staff hour (number)", height=400)
        st.caption("How to read it: a higher line means busier staff. A very low point can "
                   "mean too many hours were scheduled.")

        # Promotion days against ordinary days: same store, year, month and weekday
        st.subheader("Do promotion days pay off?")
        plain = open_days.loc[
            (open_days["Holiday"] == "Ordinary day") & (open_days["Festival"] == "Ordinary day")
        ].copy()
        plain["Year"] = plain["date"].dt.year
        promo = percent_difference(plain, plain["promo"] == 1, ["Year", "Month", "Day of week"])
        if promo.empty:
            st.info("There are no promotion days to compare in this period.")
        else:
            st.bar_chart(promo[measure], x_label="Store",
                         y_label="Difference from ordinary days (%)")
            st.caption("How to read it: +10 means promotion days did 10% better than ordinary "
                       "days on the same weekday in the same month and year.")
            st.dataframe(promo.style.format("{:+.0f}%"))
            st.info("One year has few promotion days, so choose all four years for a steadier "
                    "answer. These are sales, not profit: the data does not include costs.")