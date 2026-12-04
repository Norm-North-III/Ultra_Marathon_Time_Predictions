import datetime as dt
import functools
import streamlit as st
import pandas as pd
import requests

DAILY_VARS = ["temperature_2m_mean", "temperature_2m_max", "temperature_2m_min",
              "apparent_temperature_max", "apparent_temperature_min",
              "precipitation_sum", "rain_sum", "snowfall_sum", "precipitation_hours",
              "wind_speed_10m_max", "wind_gusts_10m_max"]
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
TIMEZONE = "auto"   # use the same value as weather.pkl
N_DAYS = 2          # race day + next day, as in weather course data
CLIM_YEARS = 10


def _get(url, **params):
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    return r.json()


@functools.lru_cache(maxsize=256)
def geocode(city):
    results = _get("https://geocoding-api.open-meteo.com/v1/search",
                   name=city, count=1, language="en").get("results")
    if not results:
        raise ValueError(f"No place found for '{city}'")
    top = results[0]
    return {"name": top["name"], "region": top.get("admin1", ""),
            "country": top.get("country", ""), "lat": top["latitude"], "lon": top["longitude"]}


# @functools.lru_cache(maxsize=256)
# def elevation_m(lat, lon):
#     st.write("Calling elevation")
#     return _get("https://api.open-meteo.com/v1/elevation", latitude=lat, longitude=lon)["elevation"][0]


def _daily(url, lat, lon, start, days):
    end = start + dt.timedelta(days=days - 1)
    data = _get(url, latitude=lat, longitude=lon, start_date=start.isoformat(),
                end_date=end.isoformat(), daily=",".join(DAILY_VARS), timezone=TIMEZONE)
    return pd.DataFrame(data["daily"])


def aggregate(days):
    """Must match how the weather features were built for training."""
    return days[DAILY_VARS].mean()


@functools.lru_cache(maxsize=256)
def weather_features(lat, lon, date):
    today = dt.date.today()
    # if date <= today - dt.timedelta(days=7):
    #     return aggregate(_daily(ARCHIVE_URL, lat, lon, date, N_DAYS)), "historical data"
    if date <= today + dt.timedelta(days=14):
        # Get the daily forecast data
        st.write("Calling forecast")
        daily = _daily(FORECAST_URL, lat, lon, date, N_DAYS)

        # # TEMPORARY DIAGNOSTICS: inspect precipitation values
        # st.write("Daily precipitation data:")
        # st.dataframe(
        #     daily[["rain_sum", "precipitation_sum", "snowfall_sum"]]
        # )

        # st.write("Precipitation summary:")
        # st.dataframe(
        #     daily[["rain_sum", "precipitation_sum", "snowfall_sum"]].describe()
        # )
        # Return the aggregated weather features as before
        return aggregate(daily), "forecast"
    years = []
    for y in range(today.year - CLIM_YEARS, today.year):
        try:
            d = date.replace(year=y)
        except ValueError:                     # Feb 29
            d = date.replace(year=y, day=28)
        years.append(aggregate(_daily(ARCHIVE_URL, lat, lon, d, N_DAYS)))
    return pd.concat(years, axis=1).mean(axis=1), f"{CLIM_YEARS}-year average for this date"


def build_features(lat, lon, date, miles, elevation_gain):
    # if elevation_gain is None:
    #     elevation_gain = miles*55  # median elevation gain per mile in our dataset
    lat, lon = round(lat, 2), round(lon, 2)           # rounding lets the cache hit
    weather, source = weather_features(lat, lon, date)
    row = weather.to_dict()
    row["distance_miles"] = miles       # rename to match your training columns
    # row["City Elevation (meters)"] = elevation_m(lat, lon)
    row["elevation_gain"] = elevation_gain
    row['temp_diff'] = weather.temperature_2m_max - weather.temperature_2m_min
    row['longitude'] = lon
    row['latitude'] = lat
    # add any other feature your model needs that can be derived or defaulted
    return pd.DataFrame([row]), source