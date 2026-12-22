"""The 2026 forecast: one regression for each store."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as sm

# Sales per customer jumped at every store on about these dates, which looks like
# price increases. The last one is the increase management has planned.
PRICE_INCREASES = {
    "2022-06-01": 1.05,
    "2023-03-01": 1.05,
    "2024-04-01": 1.04,
    "2025-05-01": 1.03,
    "2026-04-01": 1.03,
}

FALLS_GROWTH = 0.03  # Niagara Falls is too new to measure growth, so we assume 3% a year


def add_columns(days):
    """Add the columns that the regressions need."""
    days = days.copy()
    days["weekday"] = days["date"].dt.day_name()
    days["month"] = days["date"].dt.month_name()
    days["holiday"] = days["holiday"].fillna("None")
    days["event"] = days["event"].fillna("None")

    # Growth trend, counted in years from the start of 2025
    days["years"] = (days["date"] - pd.Timestamp("2025-01-01")).dt.days / 365.25

    # Downtown lost sales around October 2024 and has not won them back
    days["after_drop"] = (days["date"] >= "2024-10-01").astype(int)

    # Niagara Falls started slowly: this begins at 1 and fades towards 0
    days_since_opening = (days["date"] - pd.Timestamp("2024-05-17")).dt.days.clip(lower=0)
    days["slow_start"] = np.exp(-days_since_opening / 60)

    # Menu prices compared with early 2022
    days["price_level"] = 1.0
    for start, increase in PRICE_INCREASES.items():
        days.loc[days["date"] >= start, "price_level"] *= increase
    return days


def add_weather(days):
    """Turn the daily high and rainfall into columns for the regressions."""
    days = days.copy()
    days["temp"] = days["temp_high_c"]
    days["heat"] = (days["temp_high_c"] - 18).clip(lower=0)  # degrees above 18
    days["rain"] = np.log1p(days["precip_mm"])  # the first few mm matter most
    return days


def fit_models(sales, last_day="2025-12-31"):
    """Fit one regression per store and return them in a dictionary."""
    history = add_weather(add_columns(sales))
    # Use open days with recorded sales. Early 2022 was unusually quiet, so leave it out.
    history = history.loc[
        (history["open"] == 1)
        & history["total_sales"].notna()
        & history["date"].between("2022-04-01", last_day)
    ]

    models = {}
    for store in history["store_id"].unique():
        rows = history.loc[history["store_id"] == store].copy()
        # Divide by the price level, so growth means more demand and not higher prices
        rows["log_sales"] = np.log(rows["total_sales"] / rows["price_level"])

        formula = ("log_sales ~ C(weekday) + C(month) + C(holiday) + C(event)"
                   " + C(brock_session) + promo + temp + heat + rain")
        if store == "S05":
            rows["log_sales"] = rows["log_sales"] - FALLS_GROWTH * rows["years"]
            formula += " + slow_start"
        else:
            formula += " + years"
        if store == "S01":
            formula += " + after_drop"

        models[store] = sm.ols(formula, data=rows).fit(cov_type="HC3")
    return models

def add_weather_change(daily, warmer, rain_factor):
    """Weather columns, with a warmer or wetter summer if asked for."""
    daily = daily.copy()
    summer = daily["date"].dt.month.isin([6, 7, 8])
    daily.loc[summer, "temp_high_c"] += warmer
    daily = add_weather(daily)
    daily.loc[summer, "rain"] *= rain_factor
    return daily


def typical_weather(sales, warmer=0, rain_factor=1.0):
    """Average weather for each day of the year, 2022-2025.

    warmer and rain_factor change June, July and August only.
    """
    daily = add_weather_change(sales.drop_duplicates("date"), warmer, rain_factor)
    average = daily.groupby(daily["date"].dt.day_of_year)[["temp", "heat", "rain"]].mean()
    # Smooth over 15 days. Repeat the ends so December joins up with January.
    joined = pd.concat([average.iloc[-15:], average, average.iloc[:15]])
    return joined.rolling(15, center=True).mean().iloc[15:-15]


def make_forecast(models, days):
    """Forecast total sales for every row. Closed days stay at zero."""
    days = add_columns(days)
    days["forecast"] = 0.0
    for store, model in models.items():
        rows = days.loc[(days["store_id"] == store) & (days["open"] == 1)]
        log_sales = model.predict(rows)
        if store == "S05":
            log_sales = log_sales + FALLS_GROWTH * rows["years"]
        # exp() undoes the log. mse_resid / 2 turns a typical day into an average day.
        sales = np.exp(log_sales + model.mse_resid / 2) * rows["price_level"]
        days.loc[rows.index, "forecast"] = sales
    return days["forecast"]


def forecast_calendar(models, calendar, weather):
    """Give each calendar day its typical weather, then forecast it."""
    days = calendar.join(weather, on=calendar["date"].dt.day_of_year.rename("day_of_year"))
    return make_forecast(models, days)

def forecast_range(models, day):
    """The range that one single day should fall in, 95% of the time."""
    day = add_weather(add_columns(day))
    store = day["store_id"].iloc[0]
    # HC3 breaks down when a holiday was seen only once (as at Niagara Falls),
    # so the range uses ordinary standard errors.
    ordinary_model = models[store].model.fit()
    table = ordinary_model.get_prediction(day).summary_frame(alpha=0.05)
    growth = FALLS_GROWTH * day["years"].iloc[0] if store == "S05" else 0
    price = day["price_level"].iloc[0]
    low = np.exp(table["obs_ci_lower"].iloc[0] + growth) * price
    high = np.exp(table["obs_ci_upper"].iloc[0] + growth) * price
    return low, high


def test_forecast(sales, store_ids, train_until, test_until="2025-12-31"):
    """Hide the days after train_until, forecast them, and return the weekly % error."""
    sales = sales.loc[sales["store_id"].isin(store_ids)]
    known = sales.loc[sales["date"] <= train_until]
    hidden = sales.loc[(sales["date"] > train_until) & (sales["date"] <= test_until)]
    hidden = hidden.loc[(hidden["open"] == 0) | hidden["total_sales"].notna()].copy()

    models = fit_models(known, last_day=train_until)
    hidden["forecast"] = forecast_calendar(models, hidden, typical_weather(known))

    hidden["week"] = hidden["date"].dt.to_period("W-SUN")
    weekly = hidden.groupby(["store_id", "week"])[["total_sales", "forecast"]].sum()
    weekly = weekly.loc[weekly["total_sales"] > 0]
    error = (weekly["total_sales"] - weekly["forecast"]).abs() / weekly["total_sales"] * 100
    return error.groupby("store_id").mean()
    