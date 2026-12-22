import pandas as pd
import streamlit as st

st.set_page_config(page_title="Gull & Grind sales", layout="wide")


# --- Load the data ---
@st.cache_data
def load_sales():
    sales = pd.read_csv("data/gull_grind_daily_sales.csv", parse_dates=["date"])
    return sales


sales = load_sales()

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

st.metric(measure, f"{chosen[column].sum():,.0f}")
