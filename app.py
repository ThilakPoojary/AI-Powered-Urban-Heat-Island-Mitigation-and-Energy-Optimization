import os
import uuid
import threading
import random

from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


# ===================== CONFIG =====================
MODEL_FILE = "model.joblib"
DF_SAMPLE = "df_sample.pkl"

BENGALURU_BOUNDS = {
    "lat_min": 12.83,
    "lat_max": 13.12,
    "lon_min": 77.40,
    "lon_max": 77.78
}

FEATURES = ["NDVI", "Building_Density", "Nightlights", "Weather_Temp"]


# ===================== LOAD MODEL & DATA =====================
model = joblib.load(MODEL_FILE)

if os.path.exists(DF_SAMPLE):
    df = joblib.load(DF_SAMPLE)
else:
    raise FileNotFoundError("df_sample.pkl missing")

coords = df[["Latitude", "Longitude"]].values
nn = NearestNeighbors(n_neighbors=1).fit(coords)


# ===================== UTILITY FUNCTIONS =====================
def kelvin_to_c(k):
    return k - 273.15


def inside_bengaluru(lat, lon):
    return (
        BENGALURU_BOUNDS["lat_min"] <= lat <= BENGALURU_BOUNDS["lat_max"]
        and BENGALURU_BOUNDS["lon_min"] <= lon <= BENGALURU_BOUNDS["lon_max"]
    )


# ===================== HEALTH EFFECTS =====================
def health_effects_from_temp(temp):
    if temp < 28:
        return [
            "🟢 Low risk – Heat-related illnesses unlikely.",
            "💧 Stay hydrated when outdoors.",
            "😌 Outdoor activities generally safe."
        ]

    if 28 <= temp < 32:
        return [
            "🟡 Mild heat stress possible.",
            "💧 Increase water intake.",
            "⚠ Sensitive groups (elderly, infants) may feel discomfort."
        ]

    if 32 <= temp < 36:
        return [
            "🟠 High heat stress – dehydration & headaches likely.",
            "🚫 Avoid peak sunlight (12–4 PM).",
            "🌡 Increased risk of heat cramps & fatigue."
        ]

    return [
        "🔴 Extreme heat danger – heatstroke possible.",
        "🆘 Strictly avoid outdoor exposure from 11 AM–4 PM.",
        "💧 Drink ORS fluids regularly.",
        "🚨 Rapid heartbeat, dizziness → seek medical help."
    ]


# ===================== MITIGATION & ENERGY =====================
def mitigation_from_features(temp, ndvi, bdensity, nightlights):
    mitigation = []
    energy = []

    if temp < 28:
        mitigation += random.sample([
            "Preserve existing green cover",
            "Promote shaded pedestrian routes",
            "Encourage natural ventilation",
            "Use light-colored building exteriors"
        ], 3)

        energy += random.sample([
            "Use LED bulbs indoors",
            "Install small rooftop solar",
            "Improve window cross-ventilation"
        ], 2)

    elif 28 <= temp < 32:
        mitigation += random.sample([
            "Increase tree canopy on streets",
            "Add water bodies / mist zones",
            "Create neighbourhood mini-parks",
            "Encourage rooftop gardens"
        ], 3)

        energy += random.sample([
            "Use energy-efficient appliances",
            "Install automated timers for lights",
            "Adopt passive cooling inside homes"
        ], 2)

    elif 32 <= temp < 36:
        mitigation += random.sample([
            "Develop ventilation corridors",
            "Use reflective / cool roof paint",
            "Construct vertical gardens",
            "Start ward-level urban forests"
        ], 3)

        energy += random.sample([
            "Improve insulation of buildings",
            "Install smart meters",
            "Switch to adaptive LED lighting",
            "Use high-efficiency cooling systems"
        ], 3)

    else:
        mitigation += random.sample([
            "Setup emergency cooling shelters",
            "Convert hotspots to micro-parks",
            "Deploy high-reflectance pavements",
            "Install hydration facilities"
        ], 3)

        energy += random.sample([
            "Upgrade to inverter AC systems",
            "Reinforce home insulation",
            "Install 2–5 kW rooftop solar",
            "Deploy battery-backed energy systems"
        ], 3)

    if ndvi < 0.2:
        mitigation.append("NDVI low → urgent tree plantation required")
    elif ndvi < 0.4:
        mitigation.append("NDVI moderate → create green buffers")
    else:
        mitigation.append("NDVI healthy → preserve greenery")

    if bdensity > 6:
        mitigation.append("High density → add rooftop greenery")
    elif bdensity > 3:
        mitigation.append("Medium density → add pocket parks")
    else:
        mitigation.append("Low density → supports solar microgrids")

    if nightlights > 80:
        energy.append("High nightlights → heavy cooling load detected")
    elif nightlights > 30:
        energy.append("Medium nightlights → LED + smart timers recommended")
    else:
        energy.append("Low nightlights → promote community solar grids")

    return list(dict.fromkeys(mitigation)), list(dict.fromkeys(energy))


# ===================== ASYNC TASK SYSTEM =====================
tasks = {}
task_lock = threading.Lock()


def run_task(task_id, lat, lon, whatif=None):
    with task_lock:
        tasks[task_id] = {"status": "running"}

    try:
        if not inside_bengaluru(lat, lon):
            tasks[task_id] = {
                "status": "done",
                "result": {"error": "outside_bengaluru"}
            }
            return

        _, idx = nn.kneighbors([[lat, lon]])
        row = df.iloc[idx[0][0]].copy()

        features = {f: float(row[f]) for f in FEATURES}

        simulation_mode = False
        simulated_temp_c = None

        if isinstance(whatif, dict):
            simulation_mode = True
            for k, v in whatif.items():
                if k in features:
                    features[k] = float(v)

        X = np.array([[features[f] for f in FEATURES]])
        pred_k = float(model.predict(X)[0])
        pred_c = kelvin_to_c(pred_k)

        actual_k = float(row["LST"])
        actual_c = kelvin_to_c(actual_k)

        if simulation_mode:
            simulated_temp_c = round(pred_c, 2)

        mitigation, energy = mitigation_from_features(
            pred_c,
            features["NDVI"],
            features["Building_Density"],
            features["Nightlights"]
        )

        health = health_effects_from_temp(pred_c)

        result = {
            "lat": lat,
            "lon": lon,
            "predicted_LST_C": round(pred_c, 2),
            "actual_LST_C": round(actual_c, 2),
            "simulated_LST_C": simulated_temp_c,
            "features": features,
            "mitigation": mitigation,
            "energy": energy,
            "health": health,
            "simulation": simulation_mode
        }

        with task_lock:
            tasks[task_id] = {"status": "done", "result": result}

    except Exception as e:
        tasks[task_id] = {"status": "error", "error": str(e)}


# ===================== FLASK APP =====================
app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def home():
    return render_template("home.html")


@app.route("/explore")
def explore():
    return render_template("index_new.html")


@app.route("/effects")
def effects():
    return render_template("effects.html")


@app.route("/submit_predict", methods=["POST"])
def submit_predict():
    body = request.get_json()

    lat = float(body["lat"])
    lon = float(body["lon"])
    whatif = body.get("whatif")

    task_id = str(uuid.uuid4())

    thread = threading.Thread(
        target=run_task,
        args=(task_id, lat, lon, whatif),
        daemon=True
    )
    thread.start()

    return jsonify({"task_id": task_id}), 202


@app.route("/task_status/<task_id>")
def task_status(task_id):
    return jsonify(tasks.get(task_id, {"status": "not_found"}))


if __name__ == "__main__":
    app.run(debug=True)
