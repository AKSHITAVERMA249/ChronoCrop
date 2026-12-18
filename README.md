# ChronoCrop Phase 3 — Crop Yield Regression & Model Evaluation

## Run locally

Use Python 3.12 and extract this archive into a new folder (for example, ChronoCrop_Phase3). Open the extracted ChronoCrop folder containing app.py, model.py, data and models in VS Code. Open a new terminal. Stop any earlier ChronoCrop server before using port 8501, or add `--server.port 8503` to the launch command.

macOS:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open http://localhost:8501. The first installation downloads PyTorch, XGBoost and the dashboard dependencies. Packaged models and data are available offline after installation; interactive basemap tiles require internet. On macOS XGBoost may need Homebrew's libomp (`brew install libomp`) if the dynamic library is missing. Python 3.12 is the tested interpreter.

## Current implementation

- Historical NASA POWER climate records for Pantnagar, Dehradun, Haridwar, Meerut and Ludhiana (monthly, 1997–2023).
- Historical agricultural-year district crop records (1997–2014) and a climate-joined training panel.
- A region- and month-conditioned PyTorch LSTM learned from 12-month windows, recursively generating an agricultural-year climate sequence. A reproducible seed samples empirical innovations from the 2020–2023 one-step residuals. The path represents a hypothetical year, not a contemporary weather forecast.
- Six regression models (Linear Regression, Ridge, Decision Tree, Random Forest, XGBoost and MLP) trained separately for wheat, rice, maize, sugarcane and pearl millet (Bajra). There are 30 trained yield models. Seasonal temperature, rainfall, humidity and one-hot location are their inputs. Scaling for linear, ridge and neural-network models is fitted only on training data for each split.
- Automatic crop-specific model recommendation using validation MAE. The sidebar also lets the user choose any of the six models.
- Compare all six models on a common climate path in Yield Analysis. Report scenario metrics and warn about weather outside the observed range and poor held-out model performance.
- Chronological train, validation and test splits, MAE/RMSE/R² per crop/model, observed-versus-predicted scatter plots, benchmark and prediction CSV exports, regional predictions and PDF reports.

## Training again

Use your platform's virtual-environment Python to run `model.py`. It recreates training_panel.csv, holdout_predictions.csv, yield.joblib and metrics.json in-place, leaving the Phase 2 climate model in use. To refit that LSTM as well, run `model.py --retrain-climate`. Launch with `python -m streamlit run app.py` from the activated environment. Models are bundled so retraining is optional.

## Data provenance and preprocessing

- NASA POWER monthly point API: https://power.larc.nasa.gov/ — public NASA data. Parameters T2M (°C), RH2M (%), PRECTOTCORR (mm/day, converted to mm/month by multiplying by days in month). Five points correspond to the dashboard's locations. Annual aggregate month 13 was excluded.
- Government of India, Directorate of Economics and Statistics district-wise season-wise crop production data: https://data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0 — historical public dataset obtained through https://raw.githubusercontent.com/dibyendubiswas1998/Crop-Production-Analysis/main/DATA/crop_production.csv. Crop yields use production reported in tonnes divided by area in hectares for the selected cereal and sugarcane records. The archive contains the selected rows and derived panel. Zero/nonpositive rows and implausible yields outside 0.05–15 t/ha (cereals) or 0.05–120 t/ha (sugarcane) were removed. Where two sugarcane season labels existed in a district-year, Whole Year takes precedence.
- Pantnagar crop statistics represent Udham Singh Nagar district. Climate points approximate district weather. Wheat uses November–March, kharif rice, maize and Bajra use June–October, and sugarcane uses June–May. A crop year starts in June; wheat spans two calendar years.

## Evaluation and limitations

Climate training uses windows through 2019, with one-step MAE for 2020–2023. Holdout residuals are used to calibrate the stochastic sampler; the displayed MAE evaluates point predictions before residual sampling. Multi-month predictive skill is unvalidated. Crop regressors use the following chronological protocol:

1. Fit candidate models on 1997–2008, then rank candidates by MAE on the separate 2009–2011 validation years.
2. Refit each candidate on 1997–2011 and evaluate on untouched 2012–2014 crop years. Compare with a simple mean of the development set.
3. Refit all final application models on 1997–2014. Model recommendations remain chosen by validation MAE rather than using test outcomes.

The metrics.json file records validation and test MAE, RMSE, R² and a mean-baseline MAE. The Evaluation dashboard displays them, including negative R² where present. Held-out predictions are stored separately in data/holdout_predictions.csv. The Phase 2 and Phase 3 metrics use different time splits, so direct score differences do not isolate model improvements. Climate includes temperature, rainfall and humidity only. Millet coverage is especially sparse (only three validation samples). The recommended sugarcane model has negative held-out R², so the app warns about this. No new yield or climate observations have been added in Phase 3; the focus is improved regression benchmarking. No field-level soil nutrient data, irrigation, crop variety, farm-management or causal modeling is available. Prediction changes may be positive or negative and can saturate outside the training domain. This is a research prototype intended for demonstration and educational use.
