# Kenya COVID-19 SEIR Model

Fits an SEIR transmission model to four COVID-19 waves in Kenya and compares intervention scenarios
(reduced transmission, immunisation). Includes a hold-out option to test predictions on unused days.

**Live app:** add your Streamlit link here

**Tools:** Python, SciPy (ODE solver, least squares), pandas, Plotly, Streamlit

**Method:** latent period 4 days and infectious period 6 days are fixed assumptions. Transmission rate,
effective population and initial infections are estimated per wave. See the app for limitations.

**Data:** Our World in Data COVID-19 dataset (CC BY 4.0).

Run locally: `pip install -r requirements.txt` then `streamlit run app.py`
