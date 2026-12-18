import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import json
import numpy as np
from model import ROOT, REGIONS, CROPS, CLIMATE, MODEL_NAMES, climate_data, crop_data, load_models, generate, shifted, predict, domain_warnings
from datetime import date
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO

st.set_page_config(page_title="ChronoCrop | Climate Intelligence", page_icon="🌱", layout="wide", initial_sidebar_state="expanded")

# ---------- Theme ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f5f8f4; color: #18251d; }
[data-testid="stSidebar"] { background: #102b22; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: #edf6ee; }
[data-testid="stMain"] [data-testid="stMetric"] {
    padding: 18px 20px; background: #fff; border: 1px solid #dce7dd; border-radius: 14px;
}
[data-testid="stMain"] [data-testid="stMetricLabel"] { color: #466254; }
[data-testid="stMain"] [data-testid="stMetricValue"] { color: #173d2d; }
[data-testid="stMain"] [data-testid="stTable"] th { background: #1e6848; color: #fff !important; }
[data-testid="stMain"] [data-testid="stTable"] td { background: #fff; color: #18251d !important; }
[data-testid="stMain"] [data-testid="stTable"] tbody tr:nth-child(even) td { background: #edf4ef; }
[data-testid="stSidebar"] [data-testid="stRadio"] label { padding: 7px 10px; border-radius: 9px; }
h1,h2,h3 { font-family: 'Manrope', sans-serif; color: #173d2d; }
.hero { background: linear-gradient(115deg,#123d2c 0%,#1f6848 60%,#75a85c 100%); padding: 30px 34px; border-radius: 20px; color: white; margin-bottom: 22px; }
.hero h1 { color: white; font-size: 2.3rem; margin: 0 0 8px 0; }
.hero p { color: #e1f0e4; font-size: 1rem; margin: 0; }
.eyebrow { text-transform: uppercase; letter-spacing: 2px; font-size: .72rem; font-weight: 700; color: #bde0bd; }
.metric-card { background: white; border: 1px solid #e2ebe1; padding: 18px 20px; border-radius: 15px; box-shadow: 0 4px 16px rgba(28,61,41,.04); min-height: 108px; }
.metric-label { color:#718176; font-size:.82rem; font-weight:600; }
.metric-value { color:#173d2d; font-family:'Manrope'; font-size:1.8rem; font-weight:800; margin-top:4px; }
.metric-note { color:#7b8b7f; font-size:.75rem; margin-top:2px; }
.panel { background:white; border:1px solid #e2ebe1; border-radius:16px; padding:20px 22px; }
.tag { display:inline-block; background:#e7f3e7; color:#286342; padding:5px 10px; border-radius:30px; font-size:.75rem; font-weight:700; }
.small-muted { color:#718176; font-size:.86rem; }
div.stButton > button { background:#1e6848; color:white; border:0; border-radius:10px; font-weight:700; padding:.55rem 1rem; }
div.stButton > button:hover { background:#164d36; color:white; }
hr { border-color:#e3ebe2; }
[data-testid="stPlotlyChart"] {
    background:#ffffff;
    border:1px solid #dce7dd;
    border-radius:12px;
    overflow:hidden;
}
</style>
""", unsafe_allow_html=True)

def render_chart(figure, *, width="stretch"):
    """Apply the app's high-contrast chart colors across browser themes."""
    figure.update_layout(
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=13, color="#263b30"),
        paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
        title_font=dict(size=17, color="#173d2d"),
        legend=dict(font=dict(color="#263b30"), bgcolor="rgba(255,255,255,0.9)"),
        hoverlabel=dict(bgcolor="#ffffff",font_color="#18251d",bordercolor="#d5e2d6"),
        modebar=dict(bgcolor="rgba(255,255,255,0.9)",color="#63786b",activecolor="#1e6848"),
    )
    figure.update_xaxes(tickfont=dict(color="#35493c"),title_font=dict(color="#263b30"),
                        gridcolor="#e4ede5",zerolinecolor="#a8b9ad")
    figure.update_yaxes(tickfont=dict(color="#35493c"),title_font=dict(color="#263b30"),
                        gridcolor="#e4ede5",zerolinecolor="#a8b9ad")
    figure.update_coloraxes(colorbar=dict(tickfont=dict(color="#35493c"),title_font=dict(color="#263b30")))
    st.plotly_chart(figure,width=width,theme=None)

@st.cache_resource
def models():
    return load_models()

@st.cache_data
def history():
    return climate_data(), crop_data()

@st.cache_data
def model_data():
    return (pd.read_csv(ROOT/"data/training_panel.csv"), pd.read_csv(ROOT/"data/holdout_predictions.csv"))

@st.cache_data
def generated(region, seed, source):
    if source == "LSTM generated":
        return generate(region, seed, models(), history()[0])
    local = history()[0]
    local = local[local.region==region].copy()
    normal = local.groupby(local.date.dt.month)[CLIMATE].mean()
    dates = pd.date_range("2024-06-01",periods=12,freq="MS")
    reference = normal.loc[dates.month].reset_index(drop=True)
    reference.insert(0,"date",dates)
    return reference

def hero(title, subtitle):
    st.markdown(f'<div class="hero"><div class="eyebrow">CHRONOCROP · PHASE 3</div><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)

def scenario(region, crop, seed, temp, rain, humid, model):
    reference = generated(region, seed, source)
    stressed = shifted(reference, temp, rain, humid)
    base_y = predict(crop, region, reference, model, models())
    stress_y = predict(crop, region, stressed, model, models())
    change = (stress_y/base_y-1)*100 if base_y > 1e-6 else None
    return reference, stressed, base_y, stress_y, change

def format_change(value):
    return f"{value:+.1f}%" if value is not None else "Unavailable"

def report():
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    rows = [["Parameter", "Selected scenario"], ["Crop", crop], ["Region", region],
            ["Yield estimator", estimator], ["Temperature anomaly", f"{temp:+.1f} °C"],
            ["Rainfall change", f"{rain:+.0f}%"], ["Humidity shift", f"{humid:+.0f} percentage points"],
            ["Climate reference", source], ["Scenario seed", str(seed) if source=="LSTM generated" else "N/A"], ["Reference yield", f"{base_y:.2f} t/ha"],
            ["Scenario yield", f"{stress_y:.2f} t/ha"], ["Estimated yield change", format_change(change)], ["Held-out MAE", f"{validation['MAE']:.2f} t/ha"], ["Held-out RMSE", f"{validation['RMSE']:.2f} t/ha"], ["Held-out R²", f"{validation['R2']:.3f}"]]
    table = Table(rows, colWidths=[215,220])
    table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1e6848")),
        ("TEXTCOLOR",(0,0),(-1,0),colors.white),("GRID",(0,0),(-1,-1),.5,colors.lightgrey),
        ("PADDING",(0,0),(-1,-1),8)]))
    doc.build([Paragraph("ChronoCrop Climate Stress Assessment",styles["Title"]),
        Paragraph(f"Generated {date.today()} | Phase 3 research prototype",styles["Normal"]),
        Spacer(1,12),table,Spacer(1,12),
        Paragraph("Climate model: region-conditioned LSTM with historical residual sampling. Six trained regression families use district production/area and NASA POWER climate. Model metrics are from 2012–2014, using earlier years for model fitting and validation. Generative scenarios are hypothetical, and the models have limited historical coverage. Correlations learned from historical data cannot establish causal crop responses.",styles["BodyText"]),
        Paragraph(f"Weather outside observed range: {', '.join(outside) if outside else 'None detected for the selected crop'}.",styles["BodyText"]),
        Paragraph("Sources: NASA POWER (1997–2023); Government of India district crop statistics mirror (1997–2014).",styles["BodyText"])])
    return buffer.getvalue()

hist, records = history()
panel, holdout = model_data()
metrics = json.loads((ROOT/"models/metrics.json").read_text())
with st.sidebar:
    st.markdown("## 🌱 ChronoCrop")
    st.caption("Climate intelligence · Phase 3")
    page = st.radio("Navigation", ["Overview", "Climate Simulator", "Yield Analysis", "Climate Analytics", "Regional Risk", "Model Evaluation", "Project & Tech Stack"])
    st.divider()
    crop = st.selectbox("Crop", CROPS)
    region = st.selectbox("Study location", list(REGIONS))
    recommended = metrics["recommended"][crop]
    choice = st.selectbox("Yield model", ["Recommended", *MODEL_NAMES], key="yield_model")
    estimator = recommended if choice=="Recommended" else choice
    st.caption(f"Selected estimator: {estimator}")
    st.caption("Recommendation uses validation MAE (2009–2011).")
    temp = st.slider("Temperature anomaly (°C)", -2.0, 5.0, 2.0, .5)
    rain = st.slider("Rainfall change (%)", -60, 40, -20, 5)
    humid = st.slider("Humidity shift (percentage points)", -30, 30, -5, 5)
    source = st.selectbox("Climate reference",["Historical monthly climate","LSTM generated"],key="climate_reference")
    seed = st.number_input("Scenario seed", min_value=0, max_value=99999, value=42, step=1, disabled=source!="LSTM generated")
reference, stressed, base_y, stress_y, change = scenario(region,crop,int(seed),temp,rain,humid,estimator)
coverage = records[(records.region==region)&(records.crop==crop)]
validation = next(m for m in metrics["yield"] if m["crop"] == crop and m["model"] == estimator)
outside = sorted(set(domain_warnings(reference,crop,region,panel) + domain_warnings(stressed,crop,region,panel)))
if outside:
    st.warning("Scenario weather exceeds the observed training range for " + ", ".join(dict(zip(CLIMATE,["temperature","rainfall","humidity"]))[key] for key in outside) + ". Predictions are extrapolations.")
if validation["R2"] < 0:
    st.warning("The selected model has negative R² on the held-out test years. Use its scenarios with caution.")
if validation["MAE"] > validation["mean_baseline_MAE"]:
    st.warning("This model performed worse than the simple historical-mean baseline on the held-out crop years. Treat its scenario estimates with particular caution.")
if coverage.year.nunique()<8:
    st.warning(f"Limited training coverage: {len(coverage)} observed records for {crop} in {region}. The estimator relies heavily on other locations.")

def yield_cards():
    a,b,c = st.columns(3)
    a.metric("Reference yield", f"{base_y:.2f} t/ha")
    b.metric("Stressed yield", f"{stress_y:.2f} t/ha")
    c.metric("Estimated change", format_change(change))

if page == "Overview":
    hero("Explore climate stress and crop performance", "Historical weather and crop statistics power a regional scenario simulator.")
    yield_cards()
    a,b,c = st.columns(3)
    a.metric("Monthly climate records", f"{len(hist):,}")
    b.metric("Historical crop records", len(records))
    c.metric("Study locations", len(REGIONS))
    st.subheader("Selected scenario")
    st.caption(f"Six regression families · 30 trained crop/model combinations · Selected model: {estimator}")
    render_chart(px.bar(x=["Reference","Stress"], y=[base_y,stress_y], labels={"x":"Scenario","y":"Yield (t/ha)"},color_discrete_sequence=["#3c865e"]),width="stretch")
    st.info("Choose a crop, location and model, then adjust the climate controls. Changes reflect learned historical associations and may increase or decrease yield.")
    st.caption(f"Climate reference: {source}. Data coverage: NASA POWER 1997–2023 and district crop production statistics 1997–2014.")
elif page == "Climate Simulator":
    hero("Explore a climate pathway", "Compare historical monthly climate or an LSTM-generated sequence against a climate stress scenario.")
    if source == "LSTM generated":
        st.caption("Hypothetical generated agricultural-year pathway. The seed changes the sampled innovations.")
    else:
        st.caption("Historical monthly averages from 1997–2023, displayed in June–May growing-season order. The calendar dates label the hypothetical scenario.")
    for feature,label in zip(CLIMATE,["Temperature (°C)","Rainfall (mm/month)","Relative humidity (%)"]):
        df = pd.DataFrame({"Month":reference.date,"Reference":reference[feature],"Stress":stressed[feature]})
        render_chart(px.line(df,x="Month",y=["Reference","Stress"],markers=True,labels={"value":label,"variable":"Scenario"},color_discrete_sequence=["#528d75","#d18b49"]),width="stretch")
    downloadable = reference.merge(stressed,on="date",suffixes=("_reference","_stress"))
    st.download_button("Download generated climate path",downloadable.to_csv(index=False),"climate_scenario.csv","text/csv")
elif page == "Yield Analysis":
    hero("Crop yield analysis", "Compare the trained model’s estimates using reference and stress scenarios.")
    yield_cards()
    render_chart(px.bar(x=["Reference","Stress"],y=[base_y,stress_y],labels={"x":"Scenario","y":"Yield (t/ha)"},color_discrete_sequence=["#3c865e"]),width="stretch")
    st.subheader("Compare all six yield models")
    predictions = []
    for name in MODEL_NAMES:
        b = predict(crop,region,reference,name,models())
        s = predict(crop,region,stressed,name,models())
        predictions.append({"Model":name,"Reference":b,"Stress":s,"Change (%)":(s/b-1)*100 if b>1e-6 else None})
    comparison = pd.DataFrame(predictions)
    render_chart(px.bar(comparison,x="Model",y=["Reference","Stress"],barmode="group",labels={"value":"Yield (t/ha)","variable":"Scenario"},color_discrete_sequence=["#528d75","#d18b49"]),width="stretch")
    st.dataframe(comparison,hide_index=True,width="stretch")
    st.caption("The spread between model estimates shows disagreement. It is not a calibrated prediction interval.")
    st.download_button("Download model comparison CSV",comparison.to_csv(index=False),"crop_model_comparison.csv","text/csv")
    st.download_button("Download PDF assessment",report(),"ChronoCrop_Risk_Assessment.pdf","application/pdf")
    st.caption("Soil and irrigation variables are outside the current dataset. Yield is estimated from growing-season weather and location.")
elif page == "Climate Analytics":
    hero("Historical climate and crop data", "Explore observed district-point climate and historical district production.")
    local = hist[hist.region==region]
    for col,label in zip(CLIMATE,["Temperature (°C)","Rainfall (mm/month)","Relative humidity (%)"]):
        render_chart(px.line(local,x="date",y=col,labels={col:label},color_discrete_sequence=["#33865d"]),width="stretch")
    st.download_button("Download historical climate CSV",local.to_csv(index=False),"historical_climate.csv","text/csv")
    st.subheader("Observed crop yield")
    obs = coverage.assign(yield_t_ha=coverage.production_t/coverage.area_ha).sort_values("year")
    render_chart(px.line(obs,x="year",y="yield_t_ha",markers=True,labels={"yield_t_ha":"Yield (t/ha)"}),width="stretch")
    st.dataframe(obs,hide_index=True,width="stretch")
    st.download_button("Download observed crop records",obs.to_csv(index=False),"crop_history.csv","text/csv")
elif page == "Regional Risk":
    hero("Regional scenario comparison", "Each location uses its own climate reference and crop-yield prediction.")
    rows = []
    for r,(lat,lon) in REGIONS.items():
        _,_,b,s,pct = scenario(r,crop,int(seed),temp,rain,humid,estimator)
        rows.append({"Region":r,"lat":lat,"lon":lon,"Reference (t/ha)":b,"Stress (t/ha)":s,"Change (%)":pct,
                     "Historical crop rows":len(records[(records.region==r)&(records.crop==crop)])})
    frame = pd.DataFrame(rows)
    fig = px.scatter_map(frame,lat="lat",lon="lon",color="Change (%)" if frame["Change (%)"].notna().any() else None,hover_name="Region",
                          hover_data=["Reference (t/ha)","Stress (t/ha)","Historical crop rows"],
                          map_style="open-street-map",zoom=5.3,color_continuous_scale="RdYlGn",color_continuous_midpoint=0)
    fig.update_traces(marker_size=16)
    render_chart(fig,width="stretch")
    st.dataframe(frame.drop(columns=["lat","lon"]),hide_index=True,width="stretch")
    st.caption(f"Climate reference: {source}. Regional differences reflect the trained model and available data. OpenStreetMap tiles require network access.")
elif page == "Model Evaluation":
    hero("Model validation", "Inspect held-out performance for climate generation and crop regression.")
    st.subheader("Climate LSTM · 2020–2023 one-month-ahead holdout")
    cm = metrics["climate"]
    st.write(f"{cm['train_windows']} training windows · {cm['test_windows']} held-out windows")
    st.dataframe(pd.DataFrame({"LSTM MAE":cm["mae"],"Pooled monthly climatology MAE":cm["pooled_monthly_climatology_mae"]}),width="stretch")
    st.caption("MAE is reported in the original feature units. Recursive annual scenario skill is not measured by this one-step evaluation.")
    st.subheader("Crop regression benchmark")
    scores = pd.DataFrame(metrics["yield"])
    selected_scores = scores[scores.crop==crop].copy()
    recommended_row = selected_scores[selected_scores.model==recommended].iloc[0]
    st.info(f"Recommended for {crop}: {recommended}. Selected using 2009–2011 validation MAE; the 2012–2014 test years were reserved for evaluation.")
    c1,c2,c3 = st.columns(3)
    c1.metric("Test MAE",f"{recommended_row.MAE:.2f} t/ha")
    c2.metric("Test RMSE",f"{recommended_row.RMSE:.2f} t/ha")
    c3.metric("Test R²",f"{recommended_row.R2:.3f}")
    if recommended_row.validation_rows<8:
        st.warning(f"Only {int(recommended_row.validation_rows)} validation samples for {crop}. Model ranking is uncertain.")
    st.dataframe(selected_scores[["model","train_rows","validation_rows","test_rows","validation_MAE","MAE","RMSE","R2","mean_baseline_MAE"]].sort_values("validation_MAE"),width="stretch",hide_index=True)
    chosen_metric = st.selectbox("Benchmark metric",["MAE","RMSE","R2"],key="benchmark_metric")
    fig = px.bar(selected_scores,x="model",y=chosen_metric,color_discrete_sequence=["#33865d"],labels={"model":"Model","MAE":"Test MAE (t/ha)","RMSE":"Test RMSE (t/ha)","R2":"Test R²"})
    if chosen_metric=="MAE":
        fig.add_hline(y=float(recommended_row.mean_baseline_MAE),line_dash="dash",annotation_text="Training-mean baseline")
    render_chart(fig,width="stretch")
    st.subheader("Held-out predictions vs observed yields")
    subset = holdout[(holdout.crop==crop)&(holdout.model==estimator)]
    fig = px.scatter(subset,x="observed_t_ha",y="predicted_t_ha",color="region",hover_data=["year","error_t_ha"],
                     labels={"observed_t_ha":"Observed (t/ha)","predicted_t_ha":"Predicted (t/ha)"})
    bounds = [min(subset.observed_t_ha.min(),subset.predicted_t_ha.min()),max(subset.observed_t_ha.max(),subset.predicted_t_ha.max())]
    fig.add_shape(type="line",x0=bounds[0],y0=bounds[0],x1=bounds[1],y1=bounds[1],line=dict(dash="dash",color="#53665a"))
    render_chart(fig,width="stretch")
    st.caption(f"Selected estimator: {estimator}. Every point is an observed crop-region-year from the 2012–2014 test set; the diagonal indicates exact predictions.")
    st.download_button("Download full benchmark CSV",scores.to_csv(index=False),"model_benchmark.csv","text/csv")
    st.download_button("Download held-out predictions CSV",holdout.to_csv(index=False),"holdout_predictions.csv","text/csv")
    st.caption("Candidate selection: 1997–2008 training, 2009–2011 validation. Each model is then fitted through 2011 and tested on 2012–2014. Final application estimators use all years. Lower MAE and RMSE are better; higher R² is better. A negative R² indicates poor explanatory performance.")
else:
    hero("Inside ChronoCrop", "Data engineering, generative modeling, regression, evaluation and scenario visualization.")
    st.markdown("### Data and models")
    st.markdown("- [NASA POWER](https://power.larc.nasa.gov/) monthly point data (1997–2023)\n- [Government crop statistics](https://data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0) via [historical CSV mirror](https://github.com/dibyendubiswas1998/Crop-Production-Analysis) (1997–2014)\n- PyTorch region-conditioned LSTM with empirical innovation sampling\n- Linear Regression, Ridge, Decision Tree, Random Forest, XGBoost and MLP; chronological model selection and held-out evaluation\n- Streamlit, Pandas, Plotly and ReportLab for visualization and reporting")
    st.markdown("### Research limitations")
    st.write("The dataset covers district-level production and representative climate points. Pantnagar uses Udham Singh Nagar district crop records. The models omit soil, irrigation, farm management and technology trends. Millet refers to Bajra. This is a historical-data research prototype, not operational agricultural advice.")
