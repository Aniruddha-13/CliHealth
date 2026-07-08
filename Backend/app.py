import os
from dotenv import load_dotenv

load_dotenv()

from flask import Flask, request, jsonify, render_template
import sqlite3
import joblib
import json
import pandas as pd
import requests
import time
from werkzeug.security import generate_password_hash, check_password_hash
from precautions import generate_precautions

# -----------------------------
# CONFIG
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Ensure database.db is in the root directory (one level up from Backend)
DATABASE = os.path.join(BASE_DIR, "../database.db")

# Tell Flask where to look for your HTML files
FRONTEND_DIR = os.path.abspath(os.path.join(BASE_DIR, '../Frontend'))

# Set this via environment variable rather than hardcoding it:
#   Windows (PowerShell):  $env:OPENWEATHER_API_KEY = "your-key-here"
#   Windows (cmd):         set OPENWEATHER_API_KEY=your-key-here
#   macOS/Linux:           export OPENWEATHER_API_KEY="your-key-here"
API_KEY = os.environ.get("OPENWEATHER_API_KEY")
LAT = 18.6278
LON = 73.8131

# Initialize Flask
app = Flask(__name__, template_folder=FRONTEND_DIR, static_folder=FRONTEND_DIR, static_url_path='/')

# -----------------------------
# DATABASE CONNECTION
# -----------------------------
def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def _add_column_if_missing(conn, table, column, coltype):
    """SQLite has no 'ADD COLUMN IF NOT EXISTS', so check first."""
    existing = [row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()]
    if column not in existing:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {coltype}")

def init_db():
    """Create tables if they don't already exist, and add any new columns
    to tables that were created by an earlier version of this app. Safe to
    run on every startup — existing data is left untouched."""
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            name TEXT,
            dob TEXT,
            gender TEXT
        );

        CREATE TABLE IF NOT EXISTS user_profile (
            profile_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            smoking TEXT CHECK (smoking IN ('yes','no')),
            physical_activity TEXT CHECK (physical_activity IN ('low','medium','high')),
            exercise TEXT CHECK (exercise IN ('none','low','medium','high')),
            existing_conditions INTEGER DEFAULT 0,
            current_health_condition TEXT,
            sleep_hours REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS predictions (
            prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            prediction TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );

        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            message TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS precautions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            precaution_text TEXT NOT NULL,
            prediction TEXT,
            temperature REAL,
            humidity REAL,
            aqi REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(user_id)
        );
    """)

    # Columns added after the tables above were first created — migrate
    # existing databases forward without touching their data.
    _add_column_if_missing(conn, "users", "photo", "TEXT")
    _add_column_if_missing(conn, "predictions", "temperature", "REAL")
    _add_column_if_missing(conn, "predictions", "humidity", "REAL")
    _add_column_if_missing(conn, "predictions", "aqi", "REAL")
    _add_column_if_missing(conn, "predictions", "pm2_5", "REAL")
    _add_column_if_missing(conn, "predictions", "pm10", "REAL")

    conn.commit()
    conn.close()

init_db()

# -----------------------------
# LOAD ML MODEL
# -----------------------------
MODEL_PATH = os.path.join(BASE_DIR, "health_prediction_model.pkl")
JSON_PATH = os.path.join(BASE_DIR, "model_info.json")

package = joblib.load(MODEL_PATH)
model = package["model"]
scaler = package.get("scaler")
label_encoders = package.get("label_encoders", {})

with open(JSON_PATH, "r") as f:
    info = json.load(f)

selected_features = info["selected_features"]
target_classes = info["health_outcomes"]

# -----------------------------
# HELPER: Prediction
# -----------------------------
def predict_health(data_dict):
    df = pd.DataFrame([data_dict])
    df = df[selected_features]

    if scaler is not None:
        X = scaler.transform(df)
    else:
        X = df.values

    pred_idx = model.predict(X)[0]
    return target_classes[pred_idx]

def calculate_aqi_from_pm25(pm25):
    """Convert raw PM2.5 (µg/m3) into a 0-500 US EPA-style AQI value."""
    breakpoints = [
        (0.0, 12.0, 0, 50),
        (12.1, 35.4, 51, 100),
        (35.5, 55.4, 101, 150),
        (55.5, 150.4, 151, 200),
        (150.5, 250.4, 201, 300),
        (250.5, 350.4, 301, 400),
        (350.5, 500.4, 401, 500),
    ]
    pm25 = max(0.0, float(pm25))
    for c_lo, c_hi, i_lo, i_hi in breakpoints:
        if c_lo <= pm25 <= c_hi:
            return round(((i_hi - i_lo) / (c_hi - c_lo)) * (pm25 - c_lo) + i_lo)
    return 500  # off the top of the scale

# -----------------------------
# LIGHTWEIGHT LOGIN RATE LIMITING
# -----------------------------
# In-memory only — resets on restart and isn't shared across worker
# processes. Fine for a single-process dev/demo server; swap for
# Flask-Limiter + Redis before any real production deployment.
LOGIN_ATTEMPTS = {}
MAX_ATTEMPTS = 5
LOCKOUT_SECONDS = 60

def is_locked_out(email):
    entry = LOGIN_ATTEMPTS.get(email)
    if not entry:
        return False
    count, first_fail = entry
    if time.time() - first_fail >= LOCKOUT_SECONDS:
        LOGIN_ATTEMPTS.pop(email, None)
        return False
    return count >= MAX_ATTEMPTS

def register_failed_attempt(email):
    count, first_fail = LOGIN_ATTEMPTS.get(email, (0, time.time()))
    LOGIN_ATTEMPTS[email] = (count + 1, first_fail)

def clear_attempts(email):
    LOGIN_ATTEMPTS.pop(email, None)

# ==========================================
# UI ROUTES (Serving the HTML from Frontend/)
# ==========================================
@app.route("/")
def index(): return render_template("index.html")

@app.route("/home")
def home(): return render_template("home.html")

@app.route("/about")
def about(): return render_template("about.html")

@app.route("/dashboard")
def dashboard(): return render_template("dashboard.html")

@app.route("/survey-step1")
def survey_step1(): return render_template("survey-step1.html")

@app.route("/survey-step2")
def survey_step2(): return render_template("survey-step2.html")

@app.route("/survey-step3")
def survey_step3(): return render_template("survey-step3.html")

@app.route("/profile")
def profile_page(): return render_template("profile.html")


# ==========================================
# API ROUTES (Backend Logic)
# ==========================================

@app.route("/register", methods=["POST"])
def register():
    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400
    if len(password) < 6:
        return jsonify({"error": "Password must be at least 6 characters"}), 400

    conn = get_db()
    try:
        hashed = generate_password_hash(password)
        # users.name and users.dob are NOT NULL in the real schema — use
        # clear placeholders that /save_profile overwrites once the
        # survey completes.
        cur = conn.execute(
            "INSERT INTO users (email, password, name, dob, gender) VALUES (?, ?, ?, ?, ?)",
            (email, hashed, email, "1900-01-01", None)
        )
        conn.commit()
        return jsonify({
            "status": "success",
            "user_id": cur.lastrowid,
            "name": None,
            "profile_complete": False
        })
    except sqlite3.IntegrityError:
        return jsonify({"error": "An account with this email already exists"}), 400
    finally:
        conn.close()

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    data = request.get_json(silent=True) or {}
    email = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""

    if not email or not password:
        return jsonify({"error": "Email and password are required"}), 400

    if is_locked_out(email):
        return jsonify({"error": "Too many failed attempts. Try again in a minute."}), 429

    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()

    if user is None or not check_password_hash(user["password"], password):
        register_failed_attempt(email)
        conn.close()
        return jsonify({"error": "Invalid email or password"}), 401

    clear_attempts(email)
    profile_row = conn.execute(
        "SELECT 1 FROM user_profile WHERE user_id = ?", (user["user_id"],)
    ).fetchone()
    conn.close()

    return jsonify({
        "status": "success",
        "user_id": user["user_id"],
        "name": user["name"],
        "profile_complete": profile_row is not None
    })

@app.route("/api/profile", methods=["GET"])
def get_profile():
    user_id = request.args.get("user_id")
    if not user_id:
        return jsonify({"error": "Missing user_id"}), 400

    conn = get_db()
    user = conn.execute(
        "SELECT name, email, dob, gender, photo FROM users WHERE user_id = ?", (user_id,)
    ).fetchone()
    profile = conn.execute("""
        SELECT smoking, physical_activity, exercise, existing_conditions, current_health_condition, sleep_hours
        FROM user_profile WHERE user_id = ? ORDER BY created_at DESC LIMIT 1
    """, (user_id,)).fetchone()
    conn.close()

    if user is None:
        return jsonify({"error": "User not found"}), 404

    result = dict(user)
    result["survey"] = dict(profile) if profile else None
    return jsonify(result)

@app.route("/update_account", methods=["POST"])
def update_account():
    """Edits identity fields only (name/dob/gender/photo) — does NOT touch
    survey/health data, unlike /save_profile which is the survey-completion
    route. Kept separate so editing your name doesn't silently create a
    fresh (possibly blank) health-survey row."""
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")
    name = (data.get("name") or "").strip()
    dob = data.get("dob")
    gender = data.get("gender")

    if not user_id or not name or not dob:
        return jsonify({"error": "Name and date of birth are required"}), 400

    conn = get_db()
    try:
        conn.execute(
            "UPDATE users SET name=?, dob=?, gender=?, photo=? WHERE user_id=?",
            (name, dob, gender, data.get('photo'), user_id)
        )
        conn.commit()
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route("/change_password", methods=["POST"])
def change_password():
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")
    old_password = data.get("old_password") or ""
    new_password = data.get("new_password") or ""

    if not user_id or not old_password or not new_password:
        return jsonify({"error": "All fields are required"}), 400
    if len(new_password) < 6:
        return jsonify({"error": "New password must be at least 6 characters"}), 400

    conn = get_db()
    user = conn.execute("SELECT password FROM users WHERE user_id = ?", (user_id,)).fetchone()

    if user is None or not check_password_hash(user["password"], old_password):
        conn.close()
        return jsonify({"error": "Current password is incorrect"}), 401

    conn.execute(
        "UPDATE users SET password=? WHERE user_id=?",
        (generate_password_hash(new_password), user_id)
    )
    conn.commit()
    conn.close()
    return jsonify({"status": "success"})

@app.route("/update_survey", methods=["POST"])
def update_survey():
    """Edits the user's existing survey answers in place (UPDATE), unlike
    /save_profile (used during onboarding) which always INSERTs a new row.
    Editing from the profile page shouldn't create a fresh history row
    every time."""
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")
    if not user_id:
        return jsonify({"error": "Missing user_id"}), 400

    conditions = data.get('conditions', [])
    if isinstance(conditions, str):
        conditions = conditions.split(',') if conditions else []
    condition_list = [c.strip() for c in conditions if c.strip() and c.strip() != 'none']
    existing_conditions_count = len(condition_list)
    current_health_condition = ",".join(condition_list) if condition_list else None

    smoking = data.get('smoking')
    physical_activity = data.get('activity')
    exercise = data.get('exercise')
    sleep_hours = data.get('sleepHours')

    conn = get_db()
    try:
        latest = conn.execute(
            "SELECT profile_id FROM user_profile WHERE user_id = ? ORDER BY created_at DESC LIMIT 1",
            (user_id,)
        ).fetchone()

        if latest:
            conn.execute("""
                UPDATE user_profile
                SET smoking=?, physical_activity=?, exercise=?, existing_conditions=?, current_health_condition=?, sleep_hours=?
                WHERE profile_id=?
            """, (smoking, physical_activity, exercise, existing_conditions_count,
                  current_health_condition, sleep_hours, latest["profile_id"]))
        else:
            conn.execute("""
                INSERT INTO user_profile
                (user_id, smoking, physical_activity, exercise, existing_conditions, current_health_condition, sleep_hours)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (user_id, smoking, physical_activity, exercise,
                  existing_conditions_count, current_health_condition, sleep_hours))

        conn.commit()
        return jsonify({"status": "success"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route("/save_profile", methods=["POST"])
def save_profile():
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")

    if not user_id:
        return jsonify({"error": "Missing user_id"}), 400

    conn = get_db()
    try:
        # Update core user info
        conn.execute(
            "UPDATE users SET name=?, dob=?, gender=?, photo=? WHERE user_id=?",
            (data.get('name'), data.get('dob'), data.get('gender'), data.get('photo'), user_id)
        )

        # conditions may arrive as a list or an already-joined "a,b,c" string.
        # The real schema has no free-text "conditions" column — it stores
        # a count (existing_conditions) and a text field
        # (current_health_condition) instead, so we map into those.
        conditions = data.get('conditions', '')
        if isinstance(conditions, list):
            condition_list = conditions
        else:
            condition_list = conditions.split(',') if conditions else []
        condition_list = [c.strip() for c in condition_list if c.strip() and c.strip() != 'none']

        existing_conditions_count = len(condition_list)
        current_health_condition = ",".join(condition_list) if condition_list else None

        # Save health/lifestyle info
        conn.execute("""
            INSERT INTO user_profile
            (user_id, smoking, physical_activity, exercise, existing_conditions, current_health_condition, sleep_hours)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, data.get('smoking'), data.get('activity'), data.get('exercise'),
              existing_conditions_count, current_health_condition, data.get('sleepHours')))

        conn.commit()
        return jsonify({"status": "profile_saved"})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        conn.close()

@app.route("/save_prediction", methods=["POST"])
def save_prediction():
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")
    prediction = data.get("prediction")

    if not user_id or not prediction:
        return jsonify({"error": "Missing user_id or prediction"}), 400

    conn = get_db()
    conn.execute("INSERT INTO predictions (user_id, prediction) VALUES (?,?)", (user_id, prediction))
    conn.commit()
    conn.close()
    return jsonify({"status": "saved"})

@app.route("/history/7days", methods=["POST"])
def history():
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")

    if not user_id:
        return jsonify({"error": "Missing user_id"}), 400

    conn = get_db()
    # auto_predict already throttles inserts to ~1/hour per user, so every
    # row here is naturally an hourly reading — no further collapsing needed.
    rows = conn.execute("""
        SELECT prediction, temperature, humidity, aqi, pm2_5, pm10, created_at
        FROM predictions
        WHERE user_id = ? AND created_at >= DATETIME('now', '-7 days')
        ORDER BY created_at ASC
    """, (user_id,)).fetchall()
    conn.close()
    return jsonify([dict(row) for row in rows])

@app.route("/feedback", methods=["POST"])
def feedback():
    data = request.get_json(silent=True) or {}
    message = (data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "Feedback message is required"}), 400

    conn = get_db()
    conn.execute(
        "INSERT INTO feedback (user_id, message) VALUES (?, ?)",
        (data.get("user_id"), message)
    )
    conn.commit()
    conn.close()
    return jsonify({"status": "success"})

import datetime as dt

# -----------------------------
# PRECAUTIONS: cached, on-demand, Gemini-backed
# -----------------------------
PRECAUTION_FRESH_HOURS = 6     # under this age + no drastic change -> no nag
PRECAUTION_EXPIRE_HOURS = 24   # older than this -> don't show the old text at all
TEMP_DELTA_THRESHOLD = 5       # °C change vs when cached text was generated
AQI_DELTA_THRESHOLD = 50       # AQI points change vs when cached text was generated

def _parse_db_timestamp(ts_str):
    # SQLite CURRENT_TIMESTAMP format: 'YYYY-MM-DD HH:MM:SS' (UTC)
    return dt.datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc)

@app.route("/precautions/check", methods=["GET"])
def precautions_check():
    """Tells the frontend what to show WITHOUT calling Gemini: the cached
    text (if still valid), or a status telling it there's nothing to show
    / conditions changed enough that a refresh is worth prompting for."""
    user_id = request.args.get("user_id")
    if not user_id:
        return jsonify({"error": "Missing user_id"}), 400

    def _to_float(name):
        try:
            return float(request.args.get(name))
        except (TypeError, ValueError):
            return None

    current_temp = _to_float("temperature")
    current_aqi = _to_float("aqi")
    current_prediction = request.args.get("prediction")

    conn = get_db()
    row = conn.execute("""
        SELECT precaution_text, prediction, temperature, humidity, aqi, created_at
        FROM precautions WHERE user_id = ? ORDER BY created_at DESC LIMIT 1
    """, (user_id,)).fetchone()
    conn.close()

    if row is None:
        return jsonify({"status": "none", "text": None, "generated_at": None, "age_hours": None})

    generated_at = _parse_db_timestamp(row["created_at"])
    age_hours = (dt.datetime.now(dt.timezone.utc) - generated_at).total_seconds() / 3600.0

    if age_hours >= PRECAUTION_EXPIRE_HOURS:
        return jsonify({
            "status": "expired",
            "text": None,
            "generated_at": row["created_at"],
            "age_hours": round(age_hours, 1)
        })

    drastic = False
    if current_temp is not None and row["temperature"] is not None and abs(current_temp - row["temperature"]) >= TEMP_DELTA_THRESHOLD:
        drastic = True
    if current_aqi is not None and row["aqi"] is not None and abs(current_aqi - row["aqi"]) >= AQI_DELTA_THRESHOLD:
        drastic = True
    if current_prediction and row["prediction"] and current_prediction != row["prediction"]:
        drastic = True

    if drastic:
        status = "drastic_change"
    elif age_hours >= PRECAUTION_FRESH_HOURS:
        status = "stale_recommend_refresh"
    else:
        status = "fresh"

    return jsonify({
        "status": status,
        "text": row["precaution_text"],
        "generated_at": row["created_at"],
        "age_hours": round(age_hours, 1)
    })

def _prune_old_rows(conn, table, pk_col, user_id, keep_n):
    """Deletes rows for this user beyond the most recent keep_n, by created_at."""
    conn.execute(f"""
        DELETE FROM {table}
        WHERE user_id = ? AND {pk_col} NOT IN (
            SELECT {pk_col} FROM {table} WHERE user_id = ? ORDER BY created_at DESC LIMIT ?
        )
    """, (user_id, user_id, keep_n))

@app.route("/precautions/generate", methods=["POST"])
def precautions_generate():
    """The only route that actually calls Gemini — hit exclusively by the
    'Generate/Refresh Precautions' button click, never automatically."""
    data = request.get_json(silent=True) or {}
    user_id = data.get("user_id")
    prediction = data.get("prediction")

    if not user_id or not prediction:
        return jsonify({"error": "Missing user_id or prediction"}), 400

    temperature = data.get("temperature")
    humidity = data.get("humidity")
    aqi = data.get("aqi")

    # Pull the user's own survey answers server-side rather than trusting
    # whatever the frontend happens to send — this is health data, and the
    # DB copy is the source of truth.
    conn = get_db()
    profile = conn.execute("""
        SELECT smoking, physical_activity, exercise, existing_conditions, current_health_condition, sleep_hours
        FROM user_profile WHERE user_id = ? ORDER BY created_at DESC LIMIT 1
    """, (user_id,)).fetchone()
    conn.close()

    profile_kwargs = dict(profile) if profile else {}

    try:
        text = generate_precautions(
            prediction,
            temperature=temperature,
            humidity=humidity,
            aqi=aqi,
            **profile_kwargs
        )
    except Exception as e:
        print("Gemini Error:", repr(e))
        return jsonify({"error": f"Could not generate precautions: {e}"}), 502

    conn = get_db()
    conn.execute("""
        INSERT INTO precautions (user_id, precaution_text, prediction, temperature, humidity, aqi)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (user_id, text, prediction, temperature, humidity, aqi))
    _prune_old_rows(conn, "precautions", "id", user_id, keep_n=10)
    conn.commit()
    conn.close()

    return jsonify({
        "status": "success",
        "text": text,
        "generated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    })

def _fetch_live_weather_and_predict():
    """Hits OpenWeather + runs the model once. Same weather applies to
    every user (single fixed LAT/LON), so callers looping over many users
    should call this ONCE and reuse the result, not once per user."""
    weather = requests.get(f"https://api.openweathermap.org/data/2.5/weather?lat={LAT}&lon={LON}&units=metric&appid={API_KEY}", timeout=8).json()
    air = requests.get(f"https://api.openweathermap.org/data/2.5/air_pollution?lat={LAT}&lon={LON}&appid={API_KEY}", timeout=8).json()

    if "main" not in weather or "list" not in air:
        # OpenWeatherMap returns {"cod": 401, "message": "Invalid API key"} style
        # payloads on failure instead of raising an HTTP error.
        error_msg = weather.get("message") or air.get("message") or "Weather service unavailable"
        raise RuntimeError(error_msg)

    comp = air["list"][0]["components"]
    temperature = weather["main"]["temp"]
    humidity = weather["main"]["humidity"]
    pm25 = comp["pm2_5"]
    pm10 = comp["pm10"]
    aqi_value = calculate_aqi_from_pm25(pm25)

    data = {
        "pm2.5": pm25, "pm10": pm10, "humidity": humidity,
        "so2": comp["so2"], "no2": comp["no2"], "co": comp["co"],
        "existing_conditions": 0, "temperature": temperature
    }
    prediction = predict_health(data)

    return {
        "prediction": prediction,
        "temperature": temperature,
        "humidity": humidity,
        "aqi": aqi_value,
        "pm2_5": pm25,
        "pm10": pm10
    }

def _log_prediction_if_due(user_id, result):
    """Only logs actual risk events, throttled to 1/hour. 'No Significant
    Risk' isn't worth tracking as history, and repeated logins within the
    same hour shouldn't create duplicate rows."""
    if result["prediction"] == "No Significant Risk":
        return False

    conn = get_db()
    try:
        recent = conn.execute("""
            SELECT created_at FROM predictions
            WHERE user_id = ? AND created_at >= DATETIME('now', '-1 hour')
            ORDER BY created_at DESC LIMIT 1
        """, (user_id,)).fetchone()

        if recent is not None:
            return False

        conn.execute("""
            INSERT INTO predictions (user_id, prediction, temperature, humidity, aqi, pm2_5, pm10)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (user_id, result["prediction"], result["temperature"], result["humidity"],
              result["aqi"], result["pm2_5"], result["pm10"]))
        _prune_old_rows(conn, "predictions", "prediction_id", user_id, keep_n=200)
        conn.commit()
        return True
    finally:
        conn.close()

@app.route("/auto_predict", methods=["GET"])
def auto_predict():
    user_id = request.args.get("user_id")
    try:
        result = _fetch_live_weather_and_predict()
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Could not reach weather service: {e}"}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    if user_id:
        try:
            _log_prediction_if_due(user_id, result)
        except Exception as log_err:
            # e.g. the predictions.prediction CHECK constraint rejecting
            # a label the model returned that isn't in its allow-list.
            # Don't let a logging failure hide the live prediction.
            print(f"[auto_predict] could not log history: {log_err}")

    return jsonify(result)

# -----------------------------
# CRON-TRIGGERED HOURLY LOGGING (Render Cron Job hits this, not a browser)
# -----------------------------
# Set CRON_SECRET as an env var on Render, then point a Render Cron Job at
# this URL once an hour, e.g.:
#   curl -X POST "https://your-app.onrender.com/internal/log_all_users?secret=YOUR_SECRET"
# This is what makes history collection work even when nobody visits the
# site — page loads alone can't produce hourly data for an absent user.
CRON_SECRET = os.environ.get("CRON_SECRET", "")

@app.route("/internal/log_all_users", methods=["GET", "POST"])
def log_all_users():
    provided = request.headers.get("X-Cron-Secret") or request.args.get("secret")
    if not CRON_SECRET or provided != CRON_SECRET:
        return jsonify({"error": "Unauthorized"}), 401

    try:
        result = _fetch_live_weather_and_predict()
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    conn = get_db()
    user_ids = [row["user_id"] for row in conn.execute("SELECT user_id FROM users").fetchall()]
    conn.close()

    logged = 0
    for uid in user_ids:
        try:
            if _log_prediction_if_due(uid, result):
                logged += 1
        except Exception as e:
            print(f"[log_all_users] failed for user {uid}: {e}")

    return jsonify({"status": "success", "users_checked": len(user_ids), "logged": logged})

if __name__ == "__main__":
    app.run(debug=True)