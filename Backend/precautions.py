import requests
import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")

GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash-lite:generateContent"
)

# Returned verbatim by the model when no precautions are warranted.
# app.py checks for this exact string to decide whether to show anything.
NO_PRECAUTIONS_NEEDED = "NONE_NEEDED"


def generate_precautions(prediction, temperature=None, humidity=None, aqi=None,
                          smoking=None, physical_activity=None, exercise=None,
                          existing_conditions=None, current_health_condition=None,
                          sleep_hours=None):
    """Ask Gemini for personalized precautions given the predicted health
    risk, current climate readings, and the user's own health profile.
    Returns either a plain string of precautions, or the literal string
    NO_PRECAUTIONS_NEEDED if nothing is warranted. Raises on failure —
    caller decides how to degrade gracefully."""

    context_bits = [f"Predicted health risk: {prediction}."]
    if temperature is not None:
        context_bits.append(f"Temperature: {temperature}°C.")
    if humidity is not None:
        context_bits.append(f"Humidity: {humidity}%.")
    if aqi is not None:
        context_bits.append(f"Air Quality Index: {aqi}.")

    profile_bits = []
    if smoking:
        profile_bits.append(f"smokes: {smoking}")
    if physical_activity:
        profile_bits.append(f"physical activity level: {physical_activity}")
    if exercise and exercise != 'none':
        profile_bits.append(f"exercise level: {exercise}")
    elif exercise == 'none':
        profile_bits.append("does not exercise")
    if existing_conditions:
        profile_bits.append(f"number of existing health conditions: {existing_conditions}")
    if current_health_condition:
        profile_bits.append(f"specific conditions: {current_health_condition}")
    if sleep_hours is not None:
        profile_bits.append(f"average sleep: {sleep_hours} hours/night")

    if profile_bits:
        context_bits.append("User health profile — " + "; ".join(profile_bits) + ".")

    prompt = (
        " ".join(context_bits)
        + " Based on all of this together, decide if this specific person "
        f"needs any precautions today. If the risk is low AND their health "
        f"profile doesn't make them more vulnerable, respond with exactly "
        f"this and nothing else: {NO_PRECAUTIONS_NEEDED}\n"
        "Otherwise, respond with 3-4 short, practical precautions tailored "
        "to this person's specific conditions and today's conditions — "
        "plain text, one per line, no markdown, no numbering, no preamble."
    )

    response = requests.post(
        f"{GEMINI_URL}?key={GEMINI_API_KEY}",
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()

    return data["candidates"][0]["content"]["parts"][0]["text"].strip()