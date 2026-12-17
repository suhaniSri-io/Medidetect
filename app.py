"""
AI MediDetect - Flask Application

Educational symptom-pattern classification and healthcare-assistance project.

This application is an educational decision-support prototype.
It is not a medical diagnosis or prescription service.
For severe symptoms, chest pain, breathing difficulty, unconsciousness,
or suspected emergency, seek urgent medical care immediately.
"""

from datetime import datetime
from math import atan2, cos, radians, sin, sqrt
from pathlib import Path
import json
import logging
import os
import pickle
import time

import numpy as np
import pandas as pd
import requests
from flask import Flask, flash, redirect, render_template, request, url_for


# -------------------------------------------------------------------
# Paths and configuration
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"
DATA_DIR = BASE_DIR / "data"

MODEL_PATH_IMPROVED = MODEL_DIR / "disease_model_improved.pkl"
ENCODER_PATH_IMPROVED = MODEL_DIR / "feature_encoder_improved.pkl"

MODEL_PATH_BACKUP = MODEL_DIR / "disease_model.pkl"
ENCODER_PATH_BACKUP = MODEL_DIR / "feature_encoder.pkl"

DISEASES_PATH = DATA_DIR / "diseases.csv"
HISTORY_PATH = DATA_DIR / "history.csv"
HOSPITAL_CACHE_PATH = DATA_DIR / "hospital_cache.json"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://z.overpass-api.de/api/interpreter",
]

DEFAULT_RADIUS = 5000
MIN_RADIUS = 500
MAX_RADIUS = 50000

USER_AGENT = (
    "AI-MediDetect/1.0 (Educational project - symptom checker with hospital finder)"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("ai_medidetect")

app = Flask(__name__)
app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "change-this-secret-key-before-deployment",
)


# -------------------------------------------------------------------
# Symptom labels
# -------------------------------------------------------------------

SYMPTOMS_LIST = [
    "fever", "headache", "cough", "fatigue", "nausea", "vomiting",
    "sore_throat", "body_pain", "chest_pain", "shortness_of_breath",
    "dizziness", "joint_pain", "runny_nose", "chills", "loss_of_appetite",
    "muscle_pain", "weakness", "sneezing", "wheezing",
]

SYMPTOMS_DISPLAY = {
    "fever": "Fever",
    "headache": "Headache",
    "cough": "Cough",
    "fatigue": "Fatigue",
    "nausea": "Nausea",
    "vomiting": "Vomiting",
    "sore_throat": "Sore Throat",
    "body_pain": "Body Pain",
    "chest_pain": "Chest Pain",
    "shortness_of_breath": "Shortness of Breath",
    "dizziness": "Dizziness",
    "joint_pain": "Joint Pain",
    "runny_nose": "Runny Nose",
    "chills": "Chills",
    "loss_of_appetite": "Loss of Appetite",
    "muscle_pain": "Muscle Pain",
    "weakness": "Weakness",
    "sneezing": "Sneezing",
    "wheezing": "Wheezing",
}


# -------------------------------------------------------------------
# Default hospital recommendations
# -------------------------------------------------------------------

DEFAULT_DISEASE_HOSPITAL_MAP = {
    "common cold": {
        "priority": "general",
        "specialties": ["general practice", "clinic", "urgent care"],
        "urgency": "low",
        "advice": "Visit a general clinic or see a doctor if symptoms persist or worsen.",
    },
    "viral fever": {
        "priority": "general",
        "specialties": ["general hospital", "fever clinic", "clinic"],
        "urgency": "low",
        "advice": "Consider a clinic or general hospital assessment, especially if fever persists.",
    },
    "pneumonia": {
        "priority": "high",
        "specialties": ["chest hospital", "pulmonology", "general hospital"],
        "urgency": "high",
        "advice": "Seek prompt medical assessment, particularly for breathing difficulty or chest pain.",
    },
    "asthma": {
        "priority": "medium",
        "specialties": ["respiratory clinic", "pulmonology", "general hospital"],
        "urgency": "medium",
        "advice": "Consult a respiratory specialist or clinician for assessment.",
    },
    "heart disease": {
        "priority": "critical",
        "specialties": ["cardiology", "cardiac hospital", "emergency"],
        "urgency": "critical",
        "advice": "For chest pain or breathing difficulty, seek emergency medical care immediately.",
    },
    "diabetes": {
        "priority": "medium",
        "specialties": ["endocrinology", "general hospital", "clinic"],
        "urgency": "medium",
        "advice": "Consult a clinician for appropriate blood-sugar testing and management.",
    },
    "allergic rhinitis": {
        "priority": "low",
        "specialties": ["clinic", "general practice", "ENT"],
        "urgency": "low",
        "advice": "Visit a clinic or ENT specialist if symptoms are persistent.",
    },
}


# -------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------

model = None
label_encoder = None
symptom_columns = []
diseases_hospital_map = DEFAULT_DISEASE_HOSPITAL_MAP.copy()
diseases_info = {}
loaded_model_path = None


def get_model_paths():
    improved_pair_exists = MODEL_PATH_IMPROVED.exists() and ENCODER_PATH_IMPROVED.exists()
    backup_pair_exists = MODEL_PATH_BACKUP.exists() and ENCODER_PATH_BACKUP.exists()

    if improved_pair_exists:
        return MODEL_PATH_IMPROVED, ENCODER_PATH_IMPROVED

    if backup_pair_exists:
        return MODEL_PATH_BACKUP, ENCODER_PATH_BACKUP

    raise FileNotFoundError(
        "No complete model pair was found. Expected either "
        f"{MODEL_PATH_IMPROVED.name} + {ENCODER_PATH_IMPROVED.name}, "
        f"or {MODEL_PATH_BACKUP.name} + {ENCODER_PATH_BACKUP.name}."
    )


def load_model_files():
    global model, label_encoder, symptom_columns
    global diseases_hospital_map, loaded_model_path

    model_path, encoder_path = get_model_paths()

    logger.info("Loading model from: %s", model_path)
    logger.info("Loading encoder from: %s", encoder_path)

    with model_path.open("rb") as file:
        loaded_model = pickle.load(file)

    with encoder_path.open("rb") as file:
        encoder_data = pickle.load(file)

    if not isinstance(encoder_data, dict):
        raise TypeError(
            "The encoder file must contain a dictionary. "
            f"Found: {type(encoder_data).__name__}"
        )

    loaded_label_encoder = encoder_data.get("label_encoder")
    loaded_symptom_columns = encoder_data.get("symptom_columns")

    if loaded_label_encoder is None:
        raise ValueError("The encoder file does not contain 'label_encoder'.")

    if not loaded_symptom_columns:
        raise ValueError("The encoder file does not contain 'symptom_columns'.")

    loaded_symptom_columns = [
        str(symptom).strip().lower() for symptom in loaded_symptom_columns
    ]

    if len(set(loaded_symptom_columns)) != len(loaded_symptom_columns):
        raise ValueError("Duplicate symptom columns were found in the encoder file.")

    model_feature_names = getattr(loaded_model, "feature_names_in_", None)

    if model_feature_names is not None:
        model_feature_names = [
            str(feature).strip().lower() for feature in model_feature_names
        ]
        if model_feature_names != loaded_symptom_columns:
            raise ValueError(
                "Model feature order does not match the encoder symptom columns. "
                "Retrain and save both files together."
            )

    expected_feature_count = getattr(
        loaded_model, "n_features_in_", len(loaded_symptom_columns)
    )

    if expected_feature_count != len(loaded_symptom_columns):
        raise ValueError(
            f"Model expects {expected_feature_count} features, "
            f"but the encoder has {len(loaded_symptom_columns)}."
        )

    model = loaded_model
    label_encoder = loaded_label_encoder
    symptom_columns = loaded_symptom_columns
    diseases_hospital_map = encoder_data.get(
        "disease_hospital_map", DEFAULT_DISEASE_HOSPITAL_MAP
    )
    loaded_model_path = str(model_path)

    logger.info("Model loaded successfully: %s", type(model).__name__)
    logger.info("Feature count: %d", len(symptom_columns))


try:
    load_model_files()
except Exception as exc:
    model = None
    label_encoder = None
    symptom_columns = []
    loaded_model_path = None
    logger.error("Model loading failed. Predictions unavailable: %s", exc)


# -------------------------------------------------------------------
# Disease information and self-care guidance
# -------------------------------------------------------------------

def load_disease_information():
    global diseases_info

    if not DISEASES_PATH.exists():
        logger.warning("Disease information CSV not found: %s", DISEASES_PATH)
        diseases_info = {}
        return

    try:
        diseases_df = pd.read_csv(DISEASES_PATH)

        if "disease" not in diseases_df.columns:
            raise ValueError("diseases.csv must contain a column named 'disease'.")

        diseases_df["disease"] = (
            diseases_df["disease"].astype(str).str.strip().str.lower()
        )
        diseases_info = diseases_df.set_index("disease").to_dict("index")
        logger.info("Loaded information for %d diseases.", len(diseases_info))

    except Exception as exc:
        logger.error("Could not load disease information: %s", exc)
        diseases_info = {}


load_disease_information()


def get_disease_info(disease_name):
    return diseases_info.get(str(disease_name).strip().lower(), {})


MEDICINE_RULES = {
    "common cold": {
        "medicines": [
            "Rest, warm fluids, and saline nasal spray may provide supportive relief.",
            "Paracetamol may help fever or body pain when suitable for the person.",
        ],
        "precautions": [
            "Follow the medicine label and avoid duplicate paracetamol-containing products.",
            "Do not start antibiotics without advice from a qualified clinician.",
        ],
        "red_flags": [
            "Difficulty breathing",
            "Chest pain",
            "Confusion",
            "Symptoms that worsen or do not improve",
        ],
    },
    "viral fever": {
        "medicines": [
            "Paracetamol may help fever or body pain when suitable for the person.",
            "Drink fluids or oral rehydration solution to prevent dehydration.",
        ],
        "precautions": [
            "Rest and monitor your temperature.",
            "Do not exceed the recommended medicine dose.",
            "Do not use antibiotics unless prescribed by a clinician.",
        ],
        "red_flags": [
            "Very high fever",
            "Fever lasting more than three days",
            "Severe weakness, confusion, breathing difficulty, or dehydration",
        ],
    },
    "allergic rhinitis": {
        "medicines": [
            "Avoid known triggers such as dust, pollen, smoke, or allergens.",
            "Saline nasal spray may provide supportive relief.",
        ],
        "precautions": [
            "Some allergy medicines can cause drowsiness.",
            "Consult a pharmacist or clinician before using medicines if pregnant, breastfeeding, or taking other medicines.",
        ],
        "red_flags": [
            "Swelling of the face, lips, or tongue",
            "Wheezing or breathing difficulty",
            "Fainting or severe dizziness",
        ],
    },
    "asthma": {
        "medicines": [
            "Use only medicines or inhalers prescribed for you by a qualified clinician.",
            "Avoid smoke, dust, and other known triggers where possible.",
        ],
        "precautions": [
            "Do not share inhalers or use another person's prescription medicine.",
            "Seek medical evaluation for recurring wheeze or shortness of breath.",
        ],
        "red_flags": [
            "Severe or worsening shortness of breath",
            "Blue lips or face",
            "Difficulty speaking because of breathlessness",
        ],
    },
}


def normalize_text(value):
    return " ".join(str(value).strip().lower().split())


def get_health_advice(disease_name, disease_info=None):
    disease_key = normalize_text(disease_name)
    disease_info = disease_info or {}

    if disease_key in MEDICINE_RULES:
        return MEDICINE_RULES[disease_key]

    def as_list(value):
        if isinstance(value, list):
            return value
        return [item.strip() for item in str(value).split("|") if item.strip()]

    medicines = (
        disease_info.get("medicines")
        or disease_info.get("medicine")
        or "Consult a qualified healthcare professional for treatment advice."
    )
    precautions = (
        disease_info.get("precautions")
        or "Rest, stay hydrated, and monitor your symptoms."
    )
    red_flags = (
        disease_info.get("red_flags")
        or "Seek medical care if symptoms become severe or worsen."
    )

    return {
        "medicines": as_list(medicines),
        "precautions": as_list(precautions),
        "red_flags": as_list(red_flags),
    }


# -------------------------------------------------------------------
# Prediction and history
# -------------------------------------------------------------------

def save_prediction(symptoms, predicted_disease, confidence):
    """Save a prediction. Confidence is a decimal (0.0-1.0), stored as a percentage."""
    try:
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)

        history_row = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "symptoms": ",".join(symptoms),
            "predicted_disease": predicted_disease,
            "confidence": f"{float(confidence) * 100:.1f}%",
        }

        if HISTORY_PATH.exists():
            history_df = pd.read_csv(HISTORY_PATH)
            history_df = pd.concat(
                [history_df, pd.DataFrame([history_row])], ignore_index=True
            )
        else:
            history_df = pd.DataFrame([history_row])

        history_df.to_csv(HISTORY_PATH, index=False)
        return True

    except Exception as exc:
        logger.error("Could not save prediction history: %s", exc)
        return False


def get_prediction_history():
    try:
        if not HISTORY_PATH.exists():
            return []
        return pd.read_csv(HISTORY_PATH).to_dict("records")
    except Exception as exc:
        logger.error("Could not load history: %s", exc)
        return []


def make_feature_vector(selected_symptoms):
    if not symptom_columns:
        raise RuntimeError("Model symptom columns are unavailable.")

    selected_set = {str(s).strip().lower() for s in selected_symptoms}

    feature_row = {column: int(column in selected_set) for column in symptom_columns}
    return pd.DataFrame([feature_row], columns=symptom_columns)


def decode_disease_label(class_value):
    if label_encoder is None:
        return str(class_value)

    if isinstance(class_value, (int, np.integer)):
        return str(label_encoder.inverse_transform([int(class_value)])[0])

    return str(class_value)


def get_top_predictions(probabilities, limit=3):
    """Return the top predictions. Probabilities stay as decimals (0.0-1.0)."""
    probabilities = np.asarray(probabilities, dtype=float)
    class_values = getattr(model, "classes_", np.arange(len(probabilities)))

    predictions = []
    for position in np.argsort(probabilities)[::-1][:limit]:
        predictions.append(
            {
                "disease": decode_disease_label(class_values[position]),
                "probability": round(float(probabilities[position]), 4),
            }
        )
    return predictions


def get_hospital_recommendations(disease_name):
    disease_key = normalize_text(disease_name)

    for map_key, recommendation in diseases_hospital_map.items():
        normalized_map_key = normalize_text(map_key)
        if (
            normalized_map_key == disease_key
            or normalized_map_key in disease_key
            or disease_key in normalized_map_key
        ):
            return recommendation

    return {
        "priority": "medium",
        "specialties": ["general hospital", "clinic"],
        "urgency": "medium",
        "advice": "Consult a qualified healthcare professional for an appropriate assessment.",
    }


# -------------------------------------------------------------------
# Hospital search
# -------------------------------------------------------------------

def valid_coordinates(lat, lon):
    try:
        latitude = float(lat)
        longitude = float(lon)
    except (TypeError, ValueError):
        return None

    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        return None

    return latitude, longitude


def clamp_radius(radius):
    try:
        radius = int(radius)
    except (TypeError, ValueError):
        radius = DEFAULT_RADIUS
    return max(MIN_RADIUS, min(radius, MAX_RADIUS))


def geocode_location(location_query):
    if not location_query or not location_query.strip():
        return {"error": "Please enter a city, area, address, or pincode."}

    try:
        response = requests.get(
            NOMINATIM_URL,
            params={
                "q": location_query.strip(),
                "format": "json",
                "limit": 1,
            },
            headers={
                "User-Agent": USER_AGENT,
                "Accept-Language": "en",
                "Accept": "application/json",
            },
            timeout=10,
        )

        if response.status_code == 429:
            return {"error": "Location service is busy. Please wait a moment and try again."}

        if response.status_code != 200:
            return {"error": "Location service error. Please try again."}

        results = response.json()

        if not results:
            return {"error": f"Location '{location_query}' not found. Try a major city or area."}

        result = results[0]
        coordinates = valid_coordinates(result.get("lat"), result.get("lon"))

        if coordinates is None:
            return {"error": "Could not determine valid coordinates for this location."}

        return {
            "lat": coordinates[0],
            "lon": coordinates[1],
            "display_name": result.get("display_name", location_query),
        }

    except requests.exceptions.Timeout:
        return {"error": "Location search took too long. Check your internet connection."}

    except requests.exceptions.RequestException:
        return {"error": "Could not connect to the location service. Check your internet connection."}


def build_overpass_query(lat, lon, radius):
    """Lighter query: hospitals and clinics only, limited result count."""
    return f"""
[out:json][timeout:25];
(
  node["amenity"~"^(hospital|clinic)$"](around:{radius},{lat},{lon});
  way["amenity"~"^(hospital|clinic)$"](around:{radius},{lat},{lon});
);
out center 150;
"""


def calculate_distance_km(lat1, lon1, lat2, lon2):
    earth_radius_km = 6371.0

    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    value = sin(delta_lat / 2) ** 2 + cos(lat1) * cos(lat2) * sin(delta_lon / 2) ** 2
    return earth_radius_km * 2 * atan2(sqrt(value), sqrt(1 - value))


def get_element_coordinates(element, fallback_lat, fallback_lon):
    if element.get("center"):
        return (
            element["center"].get("lat", fallback_lat),
            element["center"].get("lon", fallback_lon),
        )
    return (element.get("lat", fallback_lat), element.get("lon", fallback_lon))


def format_address(tags, location_query=None):
    if tags.get("addr:full"):
        return tags["addr:full"]

    parts = []
    house_number = tags.get("addr:housenumber", "")
    street = tags.get("addr:street", "")

    if house_number and street:
        parts.append(f"{house_number} {street}")
    elif street:
        parts.append(street)

    for key in ("addr:suburb", "addr:city", "addr:state"):
        if tags.get(key):
            parts.append(tags[key])

    if tags.get("addr:postcode"):
        parts.append(tags["addr:postcode"])

    if parts:
        return ", ".join(parts)

    if location_query:
        return f"Near {location_query}"

    return "Address not available"


def request_overpass(query):
    """
    Try each map server in turn.
    A server is skipped straight away if it errors, times out,
    or returns something other than valid hospital data.
    """
    failures = []

    for attempt, overpass_url in enumerate(OVERPASS_URLS, 1):
        logger.info("Map server attempt %d: %s", attempt, overpass_url)

        try:
            response = requests.post(
                overpass_url,
                data={"data": query},
                headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
                timeout=(10, 25),
            )

            if response.status_code != 200:
                failures.append(f"server {attempt} returned HTTP {response.status_code}")
                logger.warning("Server %d returned HTTP %d", attempt, response.status_code)
                continue

            try:
                data = response.json()
            except ValueError:
                failures.append(f"server {attempt} sent an invalid reply")
                logger.warning("Server %d sent a non-JSON reply", attempt)
                continue

            if "elements" not in data:
                failures.append(f"server {attempt} sent no hospital data")
                continue

            logger.info("Map server success: %d elements", len(data["elements"]))
            return data

        except requests.exceptions.Timeout:
            failures.append(f"server {attempt} timed out")
            logger.warning("Server %d timed out", attempt)

        except requests.exceptions.RequestException as exc:
            failures.append(f"server {attempt} connection failed")
            logger.warning("Server %d connection error: %s", attempt, exc)

        if attempt < len(OVERPASS_URLS):
            time.sleep(1)

    raise RuntimeError(" | ".join(failures) or "no response")


def load_hospital_cache():
    try:
        return json.loads(HOSPITAL_CACHE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_hospital_cache(cache_key, result):
    try:
        cache = load_hospital_cache()
        cache[cache_key] = {
            "saved_at": datetime.now().strftime("%d %b %Y, %H:%M"),
            "result": result,
        }
        HOSPITAL_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        HOSPITAL_CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    except OSError as exc:
        logger.error("Could not save hospital cache: %s", exc)

OFFLINE_HOSPITALS_PATH = DATA_DIR / "lucknow_hospitals.json"


def find_offline_hospitals(lat, lon, radius):
    try:
        saved = json.loads(OFFLINE_HOSPITALS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    nearby = []
    for h in saved:
        d = calculate_distance_km(lat, lon, h["lat"], h["lon"])
        if d * 1000 <= radius:
            item = dict(h)
            item["distance"] = f"{d:.2f} km"
            item["_d"] = d
            nearby.append(item)

    if not nearby:
        return None

    nearby.sort(key=lambda x: x["_d"])
    for item in nearby:
        item.pop("_d")

    return {
        "hospitals": nearby[:50],
        "count": len(nearby),
        "search_location": "Lucknow (saved list)",
        "radius_km": radius / 1000,
        "offline": True,
    }

def find_nearby_hospitals(location_query=None, lat=None, lon=None, radius=DEFAULT_RADIUS):
    radius = clamp_radius(radius)
    coordinates = valid_coordinates(lat, lon)

    if coordinates is None:
        if not location_query or not location_query.strip():
            return {"error": "Please enter a location (city, area, or address)."}

        geocoded = geocode_location(location_query)
        if "error" in geocoded:
            return geocoded

        lat = geocoded["lat"]
        lon = geocoded["lon"]
        search_location = geocoded["display_name"]
    else:
        lat, lon = coordinates
        search_location = location_query or f"{lat}, {lon}"

    cache_key = f"{lat:.3f},{lon:.3f},{radius}"

    try:
        data = request_overpass(build_overpass_query(lat, lon, radius))

    except Exception as exc:
        logger.error("Hospital search failed: %s", exc)

        saved = load_hospital_cache().get(cache_key)
        if saved:
            result = dict(saved["result"])
            result["cached_at"] = saved["saved_at"]
            logger.info("Showing saved results from %s", saved["saved_at"])
            return result
        offline = find_offline_hospitals(lat, lon, radius)
        if offline:
            logger.info("Showing offline Lucknow list")
            return offline

        return {
            "error": (
                "The hospital map service is busy right now. "
                "Please try again in a few minutes."
            )
        }

    hospitals = []
    seen = set()

    for element in data.get("elements", []):
        tags = element.get("tags", {})

        hospital_lat, hospital_lon = get_element_coordinates(element, lat, lon)
        valid = valid_coordinates(hospital_lat, hospital_lon)
        if valid is None:
            continue
        hospital_lat, hospital_lon = valid

        name = (
            tags.get("name")
            or tags.get("official_name")
            or tags.get("operator")
            or "Unnamed healthcare facility"
        )

        unique_key = (name.strip().lower(), round(hospital_lat, 5), round(hospital_lon, 5))
        if unique_key in seen:
            continue
        seen.add(unique_key)

        distance_km = calculate_distance_km(lat, lon, hospital_lat, hospital_lon)

        hospitals.append(
            {
                "name": name,
                "lat": hospital_lat,
                "lon": hospital_lon,
                "address": format_address(tags, location_query),
                "phone": tags.get("phone") or tags.get("contact:phone") or "",
                "emergency": tags.get("emergency", "").lower() == "yes",
                "website": tags.get("website") or tags.get("contact:website") or "",
                "type": tags.get("amenity") or tags.get("healthcare") or "healthcare facility",
                "distance": f"{distance_km:.2f} km",
                "distance_value": distance_km,
            }
        )

    hospitals.sort(key=lambda item: item["distance_value"])
    for hospital in hospitals:
        hospital.pop("distance_value", None)

    if not hospitals:
        return {
            "error": (
                f"No healthcare facilities were found within {radius / 1000:.1f} km "
                f"of {search_location}. Try a larger radius or a nearby location."
            )
        }

    result = {
        "hospitals": hospitals[:50],
        "center": {"lat": lat, "lon": lon},
        "count": len(hospitals),
        "search_location": search_location,
        "radius_km": radius / 1000,
    }

    save_hospital_cache(cache_key, result)
    return result


# -------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template(
            "predict.html",
            symptoms_list=symptom_columns or SYMPTOMS_LIST,
            symptoms_display=SYMPTOMS_DISPLAY,
        )

    selected_symptoms = request.form.getlist("symptoms")

    if not selected_symptoms:
        flash("Please select at least one symptom.", "warning")
        return redirect(url_for("predict"))

    if model is None or label_encoder is None:
        flash(
            "The prediction model is unavailable. Check the terminal for the "
            "model-loading error, retrain the model, and restart the app.",
            "danger",
        )
        return redirect(url_for("predict"))

    valid_symptoms = [
        str(s).strip().lower()
        for s in selected_symptoms
        if str(s).strip().lower() in symptom_columns
    ]

    if not valid_symptoms:
        flash("The selected symptoms do not match the trained model.", "danger")
        return redirect(url_for("predict"))

    try:
        feature_vector = make_feature_vector(valid_symptoms)

        prediction_value = model.predict(feature_vector)[0]
        probabilities = model.predict_proba(feature_vector)[0]

        predicted_disease = decode_disease_label(prediction_value)
        top_predictions = get_top_predictions(probabilities, limit=3)
        confidence = float(probabilities[np.argmax(probabilities)])

        disease_info = get_disease_info(predicted_disease)
        health_advice = get_health_advice(predicted_disease, disease_info)

        confidence_warning = None
        if confidence < 0.5:
            confidence_warning = (
                "The model confidence is low. This result is uncertain "
                "and must not be treated as a diagnosis."
            )

        hospital_recommendation = get_hospital_recommendations(predicted_disease)

        save_prediction(valid_symptoms, predicted_disease, confidence)

        return render_template(
            "result.html",
            predicted_disease=predicted_disease,
            confidence=confidence,
            top_predictions=top_predictions,
            selected_symptoms=valid_symptoms,
            symptoms_display=SYMPTOMS_DISPLAY,
            disease_info=disease_info,
            medicines=health_advice["medicines"],
            precautions=health_advice["precautions"],
            red_flags=health_advice["red_flags"],
            confidence_warning=confidence_warning,
            hospital_recommendation=hospital_recommendation,
            hospital_urgency=hospital_recommendation["urgency"],
        )

    except Exception as exc:
        logger.error("Prediction error: %s", exc)
        flash(
            "Prediction failed. Check the terminal error and confirm that the "
            "model and encoder were trained and saved together.",
            "danger",
        )
        return redirect(url_for("predict"))


@app.route("/hospitals", methods=["GET", "POST"])
def hospitals():
    results = None
    error = None

    if request.method == "POST":
        location = request.form.get("location", "").strip()
        radius = request.form.get("radius", DEFAULT_RADIUS)

        result = find_nearby_hospitals(location_query=location, radius=radius)

        if "error" in result:
            error = result["error"]
        else:
            results = result

    return render_template("hospitals.html", results=results, error=error)


@app.route("/api/hospitals", methods=["POST"])
def hospitals_api():
    data = request.get_json(silent=True) or {}

    result = find_nearby_hospitals(
        location_query=data.get("location"),
        lat=data.get("lat"),
        lon=data.get("lon"),
        radius=data.get("radius", DEFAULT_RADIUS),
    )

    status_code = 200 if "error" not in result else 400
    return result, status_code


@app.route("/history")
def history():
    return render_template(
        "history.html",
        predictions=get_prediction_history(),
        symptoms_display=SYMPTOMS_DISPLAY,
    )


@app.route("/clear-history", methods=["POST"])
def clear_history():
    try:
        if HISTORY_PATH.exists():
            HISTORY_PATH.unlink()
            flash("History cleared successfully.", "success")
        else:
            flash("No history to clear.", "info")
    except OSError as exc:
        logger.error("Could not clear history: %s", exc)
        flash("Error clearing history.", "danger")

    return redirect(url_for("history"))


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/debug-model")
def debug_model():
    """Diagnostic page: open http://127.0.0.1:5000/debug-model to check the model."""
    return {
        "model_loaded": model is not None,
        "model_type": type(model).__name__ if model is not None else None,
        "label_encoder_loaded": label_encoder is not None,
        "loaded_model_path": loaded_model_path,
        "number_of_features": len(symptom_columns),
        "symptom_columns": symptom_columns,
    }


if __name__ == "__main__":
    app.run(
        debug=os.getenv("FLASK_DEBUG", "1") == "1",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "5000")),
    )