# ==============================================================
# backend/app.py  —  Flask API Server
#
# Run:
#   cd traffic-proj/backend
#   python app.py
#
# Endpoints:
#   POST /predict   →  predict severity from form data + optional image
#   GET  /health    →  check server status
#   GET  /stats     →  model statistics
# ==============================================================

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import joblib
import os
import uuid

# Optional TensorFlow (only needed if cnn_model.h5 exists)
try:
    from tensorflow.keras.models import load_model as keras_load
    from PIL import Image
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False

app = Flask(__name__)
CORS(app)

# ── Paths ──────────────────────────────────────────────────
BASE     = os.path.dirname(os.path.abspath(__file__))
RF_PATH  = os.path.join(BASE, 'rf_model.pkl')
CNN_PATH = os.path.join(BASE, 'cnn_model.h5')
CNN_META = os.path.join(BASE, 'cnn_meta.pkl')

# ════════════════════════════════════════════════════════════
# LOAD MODELS AT STARTUP
# ════════════════════════════════════════════════════════════

# Random Forest (required)
if not os.path.exists(RF_PATH):
    raise FileNotFoundError(
        f"rf_model.pkl not found at {RF_PATH}\n"
        "Run: python train_models.py from the project root first."
    )

rf_bundle = joblib.load(RF_PATH)
rf_model  = rf_bundle['model']
FEATURES  = rf_bundle['features']
VEH_MAP   = rf_bundle['vehicle_map']
WEA_MAP   = rf_bundle['weather_map']
TIME_MAP  = rf_bundle['time_map']
SEV_INV   = rf_bundle['inv_severity']   # {0:'Low', 1:'Medium', 2:'High'}
print(f"RF model loaded  (test acc: {rf_bundle.get('test_acc', 0):.3f})")

# CNN (optional)
cnn_model      = None
cnn_idx_to_sev = None

if TF_AVAILABLE and os.path.exists(CNN_PATH):
    cnn_model = keras_load(CNN_PATH)
    if os.path.exists(CNN_META):
        meta = joblib.load(CNN_META)
        cnn_idx_to_sev = meta.get('idx_to_severity')
    print(f"CNN model loaded  (class map: {cnn_idx_to_sev})")
else:
    print("CNN model not found — running RF only.")


# ════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════

def safe_float(value, default=0.0):
    try:
        return float(value or default)
    except (ValueError, TypeError):
        return default


def preprocess_form(form):
    """Convert raw form fields → numeric array (1, 5) for RF."""
    speed   = safe_float(form.get('speed'),   0.0)
    temp    = safe_float(form.get('temp'),    25.0)
    vehicle = VEH_MAP.get(str(form.get('vehicle', '')).strip().lower(), 0)
    weather = WEA_MAP.get(str(form.get('weather', '')).strip().lower(), 0)
    time_v  = TIME_MAP.get(str(form.get('time',    '')).strip().lower(), 0)
    return np.array([[speed, temp, vehicle, weather, time_v]])


def rf_predict(form):
    """Return (3,) probability array [p_low, p_medium, p_high]."""
    proba  = rf_model.predict_proba(preprocess_form(form))[0]
    padded = np.zeros(3)
    for i, cls in enumerate(rf_model.classes_):
        padded[int(cls)] = proba[i]
    return padded


def cnn_predict_from_file(file_storage):
    """
    Save image → run CNN → return (3,) array in [low, medium, high] order.
    Returns None on any error.
    """
    temp_path = os.path.join(BASE, f"_tmp_{uuid.uuid4().hex}.jpg")
    try:
        file_storage.save(temp_path)

        img = Image.open(temp_path).convert("RGB").resize((64, 64))
        arr = np.expand_dims(np.array(img) / 255.0, axis=0)  # (1,64,64,3)
        raw = cnn_model.predict(arr, verbose=0)[0]

        # Remap raw output indices to [low, medium, high] order
        sev_order  = {'low': 0, 'medium': 1, 'high': 2}
        ordered    = np.zeros(3)
        if cnn_idx_to_sev:
            for raw_idx, label in cnn_idx_to_sev.items():
                target = sev_order.get(label.lower())
                if target is not None:
                    ordered[target] = raw[int(raw_idx)]
        else:
            ordered = raw   # fallback: assume alphabetical low/medium/high
        return ordered

    except Exception as e:
        app.logger.warning(f"CNN prediction failed: {e}")
        return None
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def blend(rf_proba, cnn_proba):
    """Weighted blend: RF=60%, CNN=40%. Falls back to RF if no CNN."""
    if cnn_proba is not None:
        combined = 0.60 * rf_proba + 0.40 * cnn_proba
        total = combined.sum()
        return combined / total if total > 0 else combined
    return rf_proba


# ════════════════════════════════════════════════════════════
# ROUTES
# ════════════════════════════════════════════════════════════

@app.route('/predict', methods=['POST'])
def predict():
    """
    Form fields (multipart/form-data):
      speed    float        Vehicle speed in km/h
      temp     float        Ambient temperature in °C
      vehicle  str          Car | Bike | Truck
      weather  str          Clear | Rainy | Foggy
      time     str          Day | Night
      image    file (opt.)  Accident scene photo

    Response JSON:
      severity, low, medium, high, confidence, model_used, rf_proba
    """
    try:
        form = request.form

        # Validate presence
        required = ['vehicle', 'weather', 'time', 'speed', 'temp']
        missing  = [f for f in required if not form.get(f)]
        if missing:
            return jsonify({'error': f"Missing fields: {', '.join(missing)}"}), 400

        # Validate ranges
        speed = safe_float(form.get('speed'))
        temp  = safe_float(form.get('temp'))
        if not (0 <= speed <= 300):
            return jsonify({'error': 'Speed must be 0–300 km/h'}), 400
        if not (-50 <= temp <= 60):
            return jsonify({'error': 'Temperature must be -50–60 °C'}), 400

        # Predict
        rf_proba  = rf_predict(form)
        cnn_proba = None

        if cnn_model is not None and 'image' in request.files:
            f = request.files['image']
            if f and f.filename:
                cnn_proba = cnn_predict_from_file(f)

        final      = blend(rf_proba, cnn_proba)
        pred_idx   = int(np.argmax(final))
        pred_label = SEV_INV[pred_idx]
        confidence = round(float(final[pred_idx]) * 100, 1)
        model_used = 'RF + CNN Ensemble' if cnn_proba is not None else 'Random Forest'

        return jsonify({
            'severity':   pred_label,
            'low':        round(float(final[0]), 4),
            'medium':     round(float(final[1]), 4),
            'high':       round(float(final[2]), 4),
            'confidence': confidence,
            'model_used': model_used,
            'rf_proba': {
                'low':    round(float(rf_proba[0]), 4),
                'medium': round(float(rf_proba[1]), 4),
                'high':   round(float(rf_proba[2]), 4),
            }
        })

    except Exception as e:
        app.logger.error(f"/predict error: {e}", exc_info=True)
        return jsonify({'error': 'Internal server error', 'detail': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status':    'ok',
        'rf_model':  'loaded',
        'cnn_model': 'loaded' if cnn_model else 'not available',
        'features':  FEATURES
    })


@app.route('/stats', methods=['GET'])
def stats():
    return jsonify({
        'rf_test_accuracy': round(rf_bundle.get('test_acc', 0), 4),
        'rf_cv_mean':       round(rf_bundle.get('cv_mean',  0), 4),
        'features':         FEATURES,
        'classes':          SEV_INV,
        'cnn_available':    cnn_model is not None
    })


# ════════════════════════════════════════════════════════════
if __name__ == '__main__':
    debug = os.environ.get('FLASK_DEBUG', 'true').lower() == 'true'
    print(f"\nStarting Flask on http://127.0.0.1:5000  (debug={debug})")
    app.run(host='0.0.0.0', port=5000, debug=debug)
