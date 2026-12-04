import datetime as dt
import pandas as pd
import joblib
import streamlit as st
from features import build_features, geocode

bundle = joblib.load("app/model.joblib")

st.title("Ultra-marathon Trail Running Time Predictor")
mode = st.radio("Location", ["City", "Latitude / longitude"], horizontal=True)
if mode == "City":
    city = st.text_input("City", "Chamonix")
else:
    lat = st.number_input("Latitude", -90.0, 90.0, 45.9237, format="%.4f")
    lon = st.number_input("Longitude", -180.0, 180.0, 6.8694, format="%.4f")
date = st.date_input("Race date", dt.date.today() + dt.timedelta(days=365))
miles = st.number_input("Distance (miles)", 1.0, 400.0, 100.0)
elevation_gain = st.number_input("Elevation gain (m) (optional)", 0.0, 100000.0, miles*55)

if st.button("Predict"):
    try:
        if mode == "City":
            place = geocode(city)
            lat, lon = place["lat"], place["lon"]
            st.caption(f"Matched: {place['name']}, {place['region']}, {place['country']}")

        # Generate features for selected race date
        X, source = build_features(lat, lon, date, miles, elevation_gain)

        missing = [f for f in bundle["features"] if f not in X.columns]
        if missing:
            st.error(f"build_features doesn't produce: {missing}")
            st.stop()

        X = X[bundle["features"]]

        # Normal prediction
        model = bundle["model"]
        hours = float(model.predict(X)[0])
        mins = round(hours * 60)

        st.metric("Predicted mean finish time", f"{mins // 60}h {mins % 60:02d}m")
        st.caption(f"Weather used: {source}. Typical error about ±{bundle['MAE']:.1f} h. Standard deviation: {bundle['standard_deviation']:.1f} ")
        st.write("Intercept:", model.intercept_)
        st.write("Feature contributions:", 
        pd.Series(model.coef_ * X.iloc[0].values, index=X.columns))
        # st.write("Total prediction:", model.predict(X)[0])
        # Distance range warning
        lo, hi = bundle["miles_range"]
        if not lo <= miles <= hi:
            st.warning(f"Distance is outside the range the model was trained on ({lo:.0f}-{hi:.0f} mi).")

        # Original feature display
        with st.expander("Features sent to the model"):
            st.dataframe(X)
    except Exception as e:
        st.error(f"Could not predict: {e}")