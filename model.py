"""ChronoCrop training and inference on historical climate and crop records."""
from pathlib import Path
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import json
import numpy as np
import pandas as pd
import torch
# The native LSTM avoids oneDNN primitive initialization failures in Streamlit threads.
torch.backends.mkldnn.enabled = False
from torch import nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.base import clone
import argparse
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
import joblib

ROOT = Path(__file__).resolve().parent
REGIONS = {
    "Pantnagar": (29.02, 79.49), "Dehradun": (30.32, 78.03),
    "Haridwar": (29.95, 78.16), "Meerut": (28.98, 77.71),
    "Ludhiana": (30.90, 75.85),
}
CROPS = ["Wheat", "Rice", "Maize", "Sugarcane", "Millet (Bajra)"]
CLIMATE = ["temperature_c", "rainfall_mm", "humidity_pct"]
MODEL_DIR = ROOT / "models"
MODEL_NAMES = ["Linear Regression", "Ridge", "Decision Tree", "Random Forest", "XGBoost", "MLP"]
FEATURES = [*CLIMATE, *REGIONS]
TRAIN_END = 2008
VALIDATION_END = 2011

def climate_data():
    return pd.read_csv(ROOT / "data/climate_monthly.csv", parse_dates=["date"])

def crop_data():
    return pd.read_csv(ROOT / "data/crop_records.csv")

def season_months(crop):
    if crop == "Wheat":
        return [11, 12, 1, 2, 3]
    if crop == "Sugarcane":
        return [6, 7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5]
    return [6, 7, 8, 9, 10]

def features(monthly, crop, region):
    d = monthly[monthly.date.dt.month.isin(season_months(crop))]
    return [d.temperature_c.mean(), d.rainfall_mm.sum(), d.humidity_pct.mean(),
            *[int(region == r) for r in REGIONS]]

def crop_panel():
    climate = climate_data()
    crops = crop_data()
    rows = []
    for row in crops.itertuples():
        # Agricultural year starts in June. Nov–Mar wheat spans two calendar years.
        d = climate[(climate.region == row.region) &
                    (climate.date >= pd.Timestamp(row.year, 6, 1)) &
                    (climate.date < pd.Timestamp(row.year + 1, 6, 1))]
        if len(d) == 12:
            rows.append([row.region, row.crop, row.year, row.production_t / row.area_ha,
                         *features(d, row.crop, row.region)])
    return pd.DataFrame(rows, columns=["region", "crop", "year", "yield_t_ha",
                         "temperature_c", "rainfall_mm", "humidity_pct", *REGIONS])

class ClimateLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.recurrent = nn.LSTM(3 + 2 + len(REGIONS), 32, batch_first=True)
        self.output = nn.Linear(32, 3)

    def forward(self, x):
        state, _ = self.recurrent(x)
        return self.output(state[:, -1])

def climate_numpy(data):
    x = data[CLIMATE].to_numpy(dtype=np.float32, copy=True)
    x[:, 1] = np.log1p(x[:, 1])
    return x

def climate_inputs(values, dates, region):
    angle = dates.month.to_numpy() * (2 * np.pi / 12)
    conditions = np.tile([int(region == r) for r in REGIONS], (len(values), 1))
    return np.column_stack([values, np.sin(angle), np.cos(angle), conditions]).astype(np.float32)

def fit_climate(data):
    train = data[data.date.dt.year <= 2019]
    raw = climate_numpy(train)
    mean, scale = raw.mean(0), raw.std(0)
    sequences, target, years, month = [], [], [], []
    for region, d in data.groupby("region"):
        dates = pd.DatetimeIndex(d.date)
        vals = (climate_numpy(d) - mean) / scale
        x = climate_inputs(vals, dates, region)
        for i in range(12, len(x)):
            sequences.append(x[i-12:i]); target.append(vals[i])
            years.append(dates[i].year); month.append(dates[i].month)
    x, y = torch.tensor(np.array(sequences)), torch.tensor(np.array(target))
    training = np.array(years) <= 2019
    model = ClimateLSTM()
    optimizer = torch.optim.Adam(model.parameters(), lr=.005)
    for epoch in range(100):
        for ids in torch.randperm(int(training.sum())).split(64):
            pred = model(x[training][ids])
            loss = nn.functional.mse_loss(pred, y[training][ids])
            optimizer.zero_grad(); loss.backward(); optimizer.step()
    with torch.no_grad():
        pred = model(x[~training]).numpy()
        residuals = y[~training].numpy() - pred
    def natural(z):
        z = z * scale + mean
        z[:, 1] = np.expm1(z[:, 1])
        return z
    observed = natural(y[~training].numpy())
    forecast = natural(pred)
    climatology = train.assign(month=train.date.dt.month).groupby("month")[CLIMATE].mean().loc[np.array(month)[~training]].to_numpy()
    metrics = {"holdout": "2020–2023", "train_windows": int(training.sum()),
               "test_windows": int((~training).sum()),
               "mae": dict(zip(CLIMATE, np.mean(np.abs(observed-forecast), axis=0).tolist())),
               "pooled_monthly_climatology_mae": dict(zip(CLIMATE, np.mean(np.abs(observed-climatology), axis=0).tolist()))}
    torch.save({"state": model.state_dict(), "mean": mean.tolist(), "scale": scale.tolist(),
                "residuals": residuals.tolist()}, MODEL_DIR / "climate.pt")
    return metrics

def candidate_models():
    return {
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=5)),
        "Decision Tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=3, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=150, min_samples_leaf=3, random_state=42, n_jobs=1),
        "XGBoost": XGBRegressor(n_estimators=100, max_depth=2, learning_rate=.05, random_state=42, n_jobs=1),
        "MLP": TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16,8),
                solver="lbfgs", alpha=2.0, max_iter=2000, random_state=42)),
            transformer=StandardScaler()),
    }

def errors(actual, predicted):
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
            "R2": float(r2_score(actual,predicted)) if len(actual)>1 else None}

def train(retrain_climate=False):
    MODEL_DIR.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    panel = crop_panel()
    panel.to_csv(ROOT / "data/training_panel.csv", index=False)
    # Reuse the Phase 2 climate artifact unless explicitly retraining it.
    climate_metrics = (fit_climate(climate_data()) if retrain_climate or not (MODEL_DIR/"climate.pt").exists()
        else json.loads((MODEL_DIR/"metrics.json").read_text())["climate"])
    (MODEL_DIR/"climate_metrics.json").write_text(json.dumps(climate_metrics,indent=2))
    metrics = {"climate": climate_metrics, "yield": [], "recommended": {},
               "splits": {"train": "1997–2008", "validation": "2009–2011", "test": "2012–2014"}}
    models, predictions = {}, []
    for crop, d in panel.groupby("crop"):
        train_d = d[d.year <= TRAIN_END]
        val_d = d[d.year.between(TRAIN_END+1, VALIDATION_END)]
        develop_d = d[d.year <= VALIDATION_END]
        test_d = d[d.year > VALIDATION_END]
        val_baseline = np.repeat(train_d.yield_t_ha.mean(),len(val_d))
        test_baseline = np.repeat(develop_d.yield_t_ha.mean(),len(test_d))
        crop_scores = []
        for name, model in candidate_models().items():
            print(f"Training {crop}: {name}", flush=True)
            model.fit(train_d[FEATURES], train_d.yield_t_ha)
            val_pred = np.maximum(0,model.predict(val_d[FEATURES]))
            val_scores = errors(val_d.yield_t_ha,val_pred)
            model = clone(model).fit(develop_d[FEATURES],develop_d.yield_t_ha)
            test_pred = np.maximum(0,model.predict(test_d[FEATURES]))
            test_scores = errors(test_d.yield_t_ha,test_pred)
            score = {"crop":crop,"model":name,"train_rows":len(train_d),"validation_rows":len(val_d),
                     "test_rows":len(test_d),"validation_MAE":val_scores["MAE"],
                     "validation_RMSE":val_scores["RMSE"],"validation_R2":val_scores["R2"],
                     "validation_baseline_MAE":errors(val_d.yield_t_ha,val_baseline)["MAE"],
                     **test_scores,"mean_baseline_MAE":errors(test_d.yield_t_ha,test_baseline)["MAE"]}
            crop_scores.append(score)
            for record,predicted in zip(test_d.itertuples(),test_pred):
                predictions.append({"crop":crop,"model":name,"region":record.region,"year":record.year,
                                    "observed_t_ha":record.yield_t_ha,"predicted_t_ha":float(predicted),
                                    "error_t_ha":float(predicted-record.yield_t_ha)})
            models[(crop,name)] = clone(model).fit(d[FEATURES],d.yield_t_ha)
        recommended = min(crop_scores,key=lambda row:row["validation_MAE"])
        metrics["recommended"][crop] = recommended["model"]
        metrics["yield"].extend(crop_scores)
    joblib.dump(models,MODEL_DIR/"yield.joblib",compress=3)
    pd.DataFrame(predictions).to_csv(ROOT/"data/holdout_predictions.csv",index=False)
    (MODEL_DIR/"metrics.json").write_text(json.dumps(metrics,indent=2,allow_nan=False))
    print(json.dumps(metrics["recommended"],indent=2))

def domain_warnings(monthly,crop,region,panel):
    # Check the weather against all observations of this crop.
    reference = panel[panel.crop==crop][CLIMATE]
    values = features(monthly,crop,region)[:len(CLIMATE)]
    return [key for key,value in zip(CLIMATE,values) if value<reference[key].min() or value>reference[key].max()]

def load_models():
    torch.set_num_threads(1)
    checkpoint = torch.load(MODEL_DIR / "climate.pt", map_location="cpu", weights_only=True)
    climate_model = ClimateLSTM()
    climate_model.load_state_dict(checkpoint["state"])
    climate_model.eval()
    return climate_model, checkpoint, joblib.load(MODEL_DIR / "yield.joblib")

def generate(region, seed, trained, data):
    """Recursive, region-conditioned monthly draws with empirical innovation noise."""
    network, state, _ = trained
    mean, scale = np.array(state["mean"]), np.array(state["scale"])
    d = data[data.region == region].tail(12)
    history = list((climate_numpy(d)-mean)/scale)
    dates = list(pd.DatetimeIndex(d.date))
    rng = np.random.default_rng(seed)
    residuals = np.array(state["residuals"])
    output = []
    for date in pd.date_range(d.date.iloc[-1]+pd.offsets.MonthBegin(), periods=17, freq="MS"):
        inp = climate_inputs(np.array(history[-12:]), pd.DatetimeIndex(dates[-12:]), region)
        with torch.no_grad():
            z = network(torch.tensor(inp)[None]).numpy()[0] + residuals[rng.integers(len(residuals))]
        v = z*scale+mean
        v[0] = np.clip(v[0], -20, 55)
        v[1] = np.clip(v[1], 0, np.log1p(2000))
        v[2] = np.clip(v[2], 0, 100)
        output.append([date, v[0], np.expm1(v[1]), v[2]])
        history.append((v-mean)/scale); dates.append(date)
    return pd.DataFrame(output[-12:], columns=["date", *CLIMATE])

def shifted(baseline, temp, rain, humidity):
    d = baseline.copy()
    d.temperature_c += temp
    d.rainfall_mm *= 1+rain/100
    d.humidity_pct = (d.humidity_pct+humidity).clip(0,100)
    return d

def predict(crop, region, monthly, name, trained):
    model = trained[2][(crop, name)]
    x = pd.DataFrame([features(monthly,crop,region)], columns=FEATURES)
    return max(0., float(model.predict(x)[0]))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ChronoCrop models")
    parser.add_argument("--retrain-climate",action="store_true",help="Recreate the climate LSTM as well as all six yield models")
    train(parser.parse_args().retrain_climate)
