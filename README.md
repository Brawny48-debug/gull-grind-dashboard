# Gull & Grind Sales Dashboard

A dashboard for Gull & Grind Café & Creamery, a fictional chain of five coffee and ice-cream shops in Niagara. It shows daily sales from 2022 to 2025 and forecasts every store and day of 2026. It is written for an analyst who does not code.

## What the app does

- Shows how each store is doing, compared with a year earlier
- Shows when stores are busy, how much the weather matters, and whether promotions pay off
- Forecasts 2026 sales, and shows how a hotter or rainier summer would change them

To start it:

```
pip install -r requirements.txt
streamlit run app.py
```

If the terminal says `streamlit: command not found`, run `python -m streamlit run app.py` instead.

## How to use each page

Choose stores, dates and a measure in the sidebar.

| Tab | Use it to |
| --- | --- |
| Overview | See the main numbers against a year earlier, store totals and a map |
| Trends | Compare stores over time by day, week or month |
| Busy and quiet times | Compare weekdays, months, holidays, festivals and Brock sessions |
| Weather | See how sales change with temperature and rain |
| Efficiency | Track sales per customer and customers per staff hour, and check promotions |
| 2026 forecast | Compare 2025 with 2026, try a different summer, plan one day, and see how well the model fits |
| About the data | See closed days, missing values and what was done about them |

For holidays, festivals and promotions, choose all four years, because one year has too few of them.

## Forecast method and model fit

There is one regression for each store. It explains the log of daily sales using day of week, month, holiday, event, Brock session, promotion, temperature, rain and yearly growth. Because of the log, effects are percentages. Closed days in the 2026 calendar get a forecast of zero.

| Store | R-squared | Average weekly error in the test |
| --- | --- | --- |
| Downtown St. Catharines | 0.81 | 4.4% |
| Port Dalhousie Waterfront | 0.93 | 10.6% |
| Niagara-on-the-Lake | 0.94 | 6.4% |
| Brock University Campus | 0.96 | 5.8% |
| Niagara Falls Clifton Hill | 0.96 | 7.2% |

- **R-squared** is the share of the ups and downs in daily (log) sales that the model explains.
- **The test** hides 2025, forecasts it from earlier years with typical weather, and measures the miss for each week. Niagara Falls is too new for that, so only October to December 2025 was hidden. The test is slightly generous, because past price and store changes were found using the full history.
- **Why separate models?** The stores have different weeks and seasons. Downtown is quietest on Sunday, Niagara-on-the-Lake is busiest on Saturday, and Brock follows the academic year.
- **Typical weather** is the average for each time of year in 2022 to 2025, smoothed over 15 days.

Not every past year describes 2026, so there are three adjustments:

- January to March 2022 was unusually quiet and is left out.
- Downtown fell by about 14% around October 2024. The forecast uses the new, lower level.
- Niagara Falls started slowly after opening in May 2024. The model separates that from normal seasons, and assumes 3% growth a year because its history is short.

**The 3% price increase on 2026-04-01 is counted once.** Past price increases, estimated from jumps in sales per customer, are taken out before growth is measured. The forecast then uses today's prices and adds 3% from 1 April 2026.

To rebuild the forecast file, run `python make_forecast.py`.

## Closed days and missing values

- **Closed days (1,111 store-days)** are recorded as zeros. They are left out of every average.
- **Missing sales (8 store-days)** are left blank. They are not treated as zero.
- **Missing temperatures (7 dates)** are filled with the average of the day before and the day after.

### AI-Use Statement

I used Claude (Claude Opus 5.6, developed by Anthropic) to assist with selecting and testing the forecasting method, writing specific sections of the code where I encountered difficulties, particularly the forecasting component, and drafting this README. I also provided Claude with my existing code to help identify and correct errors, improve its structure, and refine its functionality to complete the dashboard within the given timeframe. I developed the application step by step using GitHub Codespaces, verified the results at each stage, and reviewed the code to ensure I understood how each component worked. Additionally, I referred to summaries of the course lectures to ensure that the methods used aligned with what was taught in class.