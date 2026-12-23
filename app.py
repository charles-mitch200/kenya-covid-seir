import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from model import INFECTIOUS_DAYS, LATENT_DAYS, fit, simulate

st.set_page_config(page_title="Kenya COVID-19 SEIR Model", layout="wide")

# Rising-to-falling windows of the main waves in the reported data
WAVES = {
    "Wave 2 (Oct 2020 - Jan 2021)": ("2020-09-20", "2021-01-15"),
    "Wave 3 (Feb - May 2021)": ("2021-02-10", "2021-05-20"),
    "Delta wave (Jul - Oct 2021)": ("2021-07-10", "2021-10-31"),
    "Omicron wave (Dec 2021 - Feb 2022)": ("2021-12-01", "2022-02-15"),
}


@st.cache_data
def load_data():
    return pd.read_csv("kenya_covid.csv", parse_dates=["date"])


@st.cache_data
def cached_fit(values):
    return fit(values)


df = load_data()
st.title("Kenya COVID-19 transmission model")
st.caption("An SEIR model fitted to reported cases, with intervention scenarios. For demonstration, not for forecasting.")

fig_all = go.Figure(go.Scatter(x=df.date, y=df.new_cases_smoothed, name="Reported cases"))
fig_all.update_layout(height=260, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Daily cases (smoothed)")

wave = st.sidebar.selectbox("Epidemic wave", list(WAVES), index=2)
start_date, end_date = (pd.Timestamp(d) for d in WAVES[wave])
fig_all.add_vrect(x0=start_date, x1=end_date, opacity=0.15, line_width=0, fillcolor="orange")
st.plotly_chart(fig_all)

obs = df[(df.date >= start_date) & (df.date <= end_date)].reset_index(drop=True)
days = len(obs)

st.sidebar.header("Fitting")
train = st.sidebar.slider("Days used to fit the model", 30, days, days, key=f"train_{wave}",
                          help="Use fewer days to see how well the model predicts the rest of the wave.")
st.sidebar.header("Scenario")
reduction = st.sidebar.slider("Reduction in transmission (%)", 0, 60, 20) / 100
vacc = st.sidebar.slider("Susceptibles immunised per day (%)", 0.0, 2.0, 0.0, 0.1) / 100
start_day = st.sidebar.slider("Intervention starts on day", 0, days - 1, min(30, days - 1), key=f"start_{wave}")

with st.spinner("Fitting model..."):
    beta, n_eff, i0 = cached_fit(tuple(obs.new_cases_smoothed.iloc[:train]))

baseline = simulate(beta, n_eff, i0, days)
scenario = simulate(beta, n_eff, i0, days, reduction, start_day, vacc)
r0 = beta * INFECTIOUS_DAYS
mae = float(np.mean(np.abs(baseline - obs.new_cases_smoothed)))
averted = baseline.sum() - scenario.sum()

a, b, c, d = st.columns(4)
a.metric("R at start of wave", f"{r0:.2f}")
b.metric("Mean absolute error", f"{mae:,.0f} cases/day")
c.metric("Scenario peak", f"{scenario.max():,.0f}",
         f"{(scenario.max() / baseline.max() - 1) * 100:+.0f}% vs fitted", delta_color="inverse")
d.metric("Cases averted", f"{averted:,.0f}", f"{averted / baseline.sum() * 100:.0f}% of fitted total",
         delta_color="off")

fig = go.Figure()
fig.add_scatter(x=obs.date, y=obs.new_cases_smoothed, name="Reported", mode="markers")
fig.add_scatter(x=obs.date, y=baseline, name="Fitted model")
fig.add_scatter(x=obs.date, y=scenario, name="Scenario", line=dict(dash="dash"))
fig.add_vline(x=obs.date.iloc[start_day], line_dash="dot", line_color="gray")
if train < days:
    fig.add_vrect(x0=obs.date.iloc[train - 1], x1=obs.date.iloc[-1], opacity=0.1, line_width=0,
                  annotation_text="Not used in fit", annotation_position="top left")
fig.update_layout(height=450, yaxis_title="Daily cases", margin=dict(l=0, r=0, t=30, b=0))
st.plotly_chart(fig)

st.download_button("Download results (CSV)",
                   pd.DataFrame({"date": obs.date, "reported": obs.new_cases_smoothed,
                                 "fitted": baseline, "scenario": scenario}).to_csv(index=False),
                   file_name="seir_results.csv", mime="text/csv")

with st.expander("Method and limitations"):
    st.markdown(f"""
**Model:** Susceptible, Exposed, Infectious, Removed. Latent period fixed at {LATENT_DAYS:.0f} days and
infectious period at {INFECTIOUS_DAYS:.0f} days for all waves. Transmission rate ({beta:.3f} per day),
effective population ({n_eff:,.0f}) and initial infections ({i0:,.0f}) are estimated by least squares
on square-root case counts.

**Limitations**
- Reported cases undercount infections and depend on testing.
- The smoothed series steps weekly, which reflects weekly reporting in the source.
- The effective population is a fitting quantity, not Kenya's population.
- One constant transmission rate per wave. No age structure, geography, reinfection or waning immunity.
- No uncertainty intervals. Early-wave fits can predict the peak badly: try fitting on fewer days.
- Scenarios are illustrative "what if" comparisons, not estimates of real policy effects.

**Data:** Our World in Data COVID-19 dataset (CC BY 4.0).
""")
