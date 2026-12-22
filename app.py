import pandas as pd
import streamlit as st
from statsmodels.stats.diagnostic import acorr_breusch_godfrey, het_white
from forecast_model import (add_weather, fit_models, forecast_calendar, forecast_range,
                            make_forecast, test_forecast, typical_weather)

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

@st.cache_resource
def get_models():
    """Fit the five regressions once, then reuse them."""
    return fit_models(sales)


calendar = pd.read_csv("data/gull_grind_calendar_2026.csv", parse_dates=["date"])


def add_up(days, values, step):
    """Weekly (Monday to Sunday) or monthly totals."""
    if step == "Month":
        return values.groupby(days["date"].dt.month_name(), sort=False).sum()
    monday = days["date"] - pd.to_timedelta(days["date"].dt.day_of_week, unit="D")
    return values.groupby(monday).sum()

with forecast:
    st.header("What should we expect in 2026?")
    st.write("Choose stores in the sidebar. The sidebar's dates and measure do not apply here: "
             "this tab always compares total sales in 2025 and 2026.")
    forecast_step = st.radio("Show totals by", ["Week", "Month"], horizontal=True)

    st.subheader("What if the summer is different?")
    left, right = st.columns(2)
    warmer = left.slider("June to August temperature, compared with usual (°C)",
                         -4.0, 4.0, 0.0, 0.5)
    rainy_days = right.slider("Share of June to August days with rain (usual is 39%)", 10, 80, 39)

    models = get_models()
    plan = calendar.copy()
    plan["typical"] = forecast_calendar(models, calendar, typical_weather(sales))
    plan["your_summer"] = forecast_calendar(
        models, calendar, typical_weather(sales, warmer, rainy_days / 39)
    )
    plan = plan.loc[plan["store_name"].isin(stores)]
    actual = sales.loc[(sales["date"].dt.year == 2025) & sales["store_name"].isin(stores)]

    total_2025 = actual["total_sales"].sum()
    total_2026 = plan["typical"].sum()
    total_summer = plan["your_summer"].sum()
    box1, box2, box3 = st.columns(3)
    box1.metric("2025 actual ($)", f"{total_2025:,.0f}")
    box2.metric("2026 forecast, typical weather ($)", f"{total_2026:,.0f}",
                f"{(total_2026 / total_2025 - 1) * 100:+.1f}% vs 2025")
    box3.metric("2026 forecast, your summer ($)", f"{total_summer:,.0f}",
                f"{(total_summer / total_2026 - 1) * 100:+.1f}% vs typical weather")

    # Line up 2025 with 2026. The matching week is 52 weeks later.
    last_year = add_up(actual, actual["total_sales"], forecast_step)
    if forecast_step == "Week":
        last_year.index = last_year.index + pd.Timedelta(weeks=52)
    comparison = pd.DataFrame({
        "2025 actual": last_year,
        "2026 forecast": add_up(plan, plan["typical"], forecast_step),
        "2026 with your summer": add_up(plan, plan["your_summer"], forecast_step),
    })
    if forecast_step == "Month":
        comparison = comparison.reindex(MONTHS)

    st.subheader(f"Total sales per {forecast_step.lower()}, 2025 and 2026")
    chart_lines = comparison.copy()
    if warmer == 0 and rainy_days == 39:
        chart_lines = chart_lines.drop(columns="2026 with your summer")
    if forecast_step == "Month":
        chart_lines.index = pd.date_range("2026-01-01", periods=12, freq="MS")
    st.line_chart(chart_lines, x_label="Date in 2026", y_label="Total sales ($)", height=450,
                  color=["#8a919c", "#257de0", "#f47230"][:len(chart_lines.columns)])
    st.caption("How to read it: grey is 2025, and blue is the forecast for the matching "
               f"{forecast_step.lower()} of 2026. An orange line appears when you move a slider.")

    comparison["Change from 2025 (%)"] = (
        comparison["2026 forecast"] / comparison["2025 actual"] - 1
    ) * 100
    if forecast_step == "Week":
        comparison.index = comparison.index.strftime("%Y-%m-%d")
    comparison = comparison.rename_axis(
        "Month" if forecast_step == "Month" else "Week starting"
    )
    st.dataframe(comparison.style.format("{:,.0f}", na_rep="-").format(
        "{:+.1f}", subset="Change from 2025 (%)", na_rep="-"))

    st.info("About the price increase: we took past price increases out of the history before "
            "measuring growth. The forecast uses today's prices and adds 3% from 1 April 2026 "
            "only, so the increase is counted once.")

@st.cache_data
def get_test_errors():
    """Average weekly error when the most recent sales are hidden from the model."""
    older_stores = test_forecast(sales, ["S01", "S02", "S03", "S04"], "2024-12-31")
    falls_store = test_forecast(sales, ["S05"], "2025-09-30")
    return pd.concat([older_stores, falls_store])


with forecast:
    # --- Plan one day ---
    st.header("Plan a day")
    st.write("Enter the weather you expect, then press the button.")
    col1, col2 = st.columns(2)
    with col1:
        plan_store = st.selectbox("Store to plan", stores)
        plan_date = st.date_input("Day to plan", pd.Timestamp("2026-07-04"),
                                  min_value=pd.Timestamp("2026-01-01"),
                                  max_value=pd.Timestamp("2026-12-31"))
        plan_high = st.number_input("Expected high (°C)", -20, 34, 26)
        plan_rain = st.number_input("Expected rain or snow (mm)", 0, 50, 0)
        pressed = st.button("Generate forecast")
    with col2:
        if pressed:
            day = calendar.loc[(calendar["store_name"] == plan_store)
                               & (calendar["date"] == pd.Timestamp(plan_date))].copy()
            if day["open"].iloc[0] == 0:
                st.info("This store is planned to be closed on that day.")
            else:
                day["temp_high_c"] = plan_high
                day["precip_mm"] = plan_rain
                day_sales = make_forecast(models, add_weather(day)).iloc[0]
                range_low, range_high = forecast_range(models, day)
                st.metric("Expected total sales ($)", f"{day_sales:,.0f}")
                st.write(f"Most days like this should land between {range_low:,.0f} "
                         f"and {range_high:,.0f} dollars.")

    # --- How well does the model fit? ---
    st.header("How far can we trust the forecast?")
    names = calendar.drop_duplicates("store_id").set_index("store_id")["store_name"]
    fit = pd.DataFrame({
        "Store": names,
        "R-squared": pd.Series({store: model.rsquared for store, model in models.items()}),
        "Average weekly error in the test (%)": get_test_errors(),
    }).set_index("Store")
    st.dataframe(fit.style.format({"R-squared": "{:.2f}",
                                   "Average weekly error in the test (%)": "{:.1f}"}))
    st.write("**R-squared** is the share of the ups and downs in daily sales that the model "
             "explains, and 1.00 is perfect. **The test** hides 2025, forecasts it from earlier "
             "years with typical weather, and measures the miss for each week. Niagara Falls is "
             "too new for that, so only October to December 2025 was hidden.")
    st.write("Port Dalhousie has the biggest error because its sales depend most on the weather, "
             "which nobody can know a year ahead.")

@st.cache_data
def get_checks(store_id):
    """p-values of the Breusch-Godfrey and White's tests for one store."""
    model = get_models()[store_id]
    serial_p = acorr_breusch_godfrey(model, nlags=7)[3]
    spread_p = het_white(model.resid, model.model.exog)[3]
    return serial_p, spread_p


with forecast:
    # --- Checks on what the model missed (the residuals) ---
    with st.expander("Technical checks on the model"):
        check_store = st.selectbox("Store to check", list(names))
        check_id = names[names == check_store].index[0]
        model = models[check_id]
        residuals = pd.DataFrame({"Date": sales["date"], "Miss": model.resid}).dropna()
        st.subheader(f"What the model missed: {check_store}")
        st.scatter_chart(residuals, x="Date", y="Miss", x_label="Date",
                         y_label="Miss (0.1 is about 10%)", height=400)
        st.caption("How to read it: each dot is one day. A healthy model scatters its dots "
                   "evenly around zero, with no waves or patterns.")

        serial_p, spread_p = get_checks(check_id)
        st.write(f"**Breusch-Godfrey test** (is a miss followed by a similar miss?): "
                 f"p = {serial_p:.3f}, {'pass' if serial_p >= 0.05 else 'warning'}")
        st.write(f"**White's test** (are the misses equally wide everywhere?): "
                 f"p = {spread_p:.3f}, {'pass' if spread_p >= 0.05 else 'warning'}")
        st.write("A warning on White's test does not bias the forecast. We use robust (HC3) "
                 "standard errors to allow for it.")
        if st.checkbox("Show the full regression output"):
            st.text(model.summary().as_text())

with about:
    st.header("About the data")
    st.write(f"The history has {len(sales):,} rows: one for each store on each day from "
             "1 January 2022 to 31 December 2025. The data is simulated and the company is "
             "fictional. This tab covers all stores and dates, whatever you chose in the sidebar.")

    st.subheader("Closed days")
    closed = sales.loc[sales["open"] == 0]
    st.write(f"Stores were closed on {len(closed):,} store-days, which the file records as zeros. "
             "We leave them out of every average, because a closed day is not a slow day.")
    day_counts = sales.groupby("store_name")["open"].agg(["sum", "size"])
    st.dataframe(pd.DataFrame({
        "Open days": day_counts["sum"],
        "Closed days": day_counts["size"] - day_counts["sum"],
    }).rename_axis("Store"))

    st.subheader("Missing sales")
    missing = sales.loc[(sales["open"] == 1) & sales["total_sales"].isna()]
    st.write(f"On {len(missing)} open store-days, sales and customers were not recorded. We left "
             "them blank, because a missing value is not a zero. Averages and the forecast skip "
             "them, so a total that includes one of these days is slightly too low.")
    st.dataframe(pd.DataFrame({
        "Date": missing["date"].dt.strftime("%Y-%m-%d"),
        "Store": missing["store_name"],
    }), hide_index=True)

    st.subheader("Missing temperatures")
    no_temp = sales.loc[sales["temp_missing"]].drop_duplicates("date")
    st.write(f"The daily high was missing on {len(no_temp)} dates. We filled each one with the "
             "average of the day before and the day after.")
    st.dataframe(pd.DataFrame({
        "Date": no_temp["date"].dt.strftime("%Y-%m-%d"),
        "Temperature we used (°C)": no_temp["temp_high_c"].round(1),
    }), hide_index=True)

    st.subheader("Unusual periods")
    st.write("- **January to March 2022** was unusually quiet, so the forecast ignores it.\n"
             "- **Downtown** lost about 14% of its sales around October 2024 and has not won "
             "them back. The data does not say why.\n"
             "- **Niagara Falls** opened on 17 May 2024 and took several months to build up.\n"
             "- **Prices** seem to have risen around June 2022, March 2023, April 2024 and "
             "May 2025, because sales per customer jumped at every store.")
