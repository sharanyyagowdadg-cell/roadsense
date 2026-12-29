import json
import sqlite3
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_js_eval import get_geolocation
from ultralytics import YOLO

BASE = Path(__file__).parent
MODEL_PATH = BASE / "best.pt"
DB_PATH = BASE / "reports.db"
PHOTOS = BASE / "photos"
LEVELS = {"High": 3, "Medium": 2, "Low": 1}
STATUSES = ["Reported", "In progress", "Fixed"]


def database():
    db = sqlite3.connect(DB_PATH)
    db.execute(
        "CREATE TABLE IF NOT EXISTS reports (id INTEGER PRIMARY KEY, created TEXT,"
        " place TEXT, lat REAL, lon REAL, hazards TEXT, severity TEXT,"
        " status TEXT, photo TEXT)"
    )
    return db


def severity(name, area_ratio):
    """Simple rule: hazard type plus how much of the photo it covers."""
    if name in ("pothole", "alligator_crack"):
        return "High" if area_ratio > 0.05 else "Medium"
    return "Medium" if area_ratio > 0.10 else "Low"


@st.cache_resource
def load_model():
    return YOLO(str(MODEL_PATH))


DRIVE_HTML = """
<button id="rs-start" style="font-size:1.2rem;padding:12px 20px">Start drive mode</button>
<div id="rs-msg" style="font-size:1.5rem;margin-top:16px;padding:16px;border-radius:8px">
Not started</div>
<script>
(() => {
  const hazards = __DATA__;
  const msg = document.getElementById("rs-msg");
  const warned = new Set();
  const metres = (a, b, c, d) => {
    const r = Math.PI / 180;
    const x = Math.sin((c - a) * r / 2) ** 2 +
      Math.cos(a * r) * Math.cos(c * r) * Math.sin((d - b) * r / 2) ** 2;
    return 12742000 * Math.asin(Math.sqrt(x));
  };
  if (window.rsWatch !== undefined) navigator.geolocation.clearWatch(window.rsWatch);
  document.getElementById("rs-start").addEventListener("click", () => {
    msg.textContent = "Finding your location...";
    speechSynthesis.speak(new SpeechSynthesisUtterance("Drive mode on"));
    window.rsWatch = navigator.geolocation.watchPosition(pos => {
      const near = hazards
        .map(h => ({...h, m: metres(pos.coords.latitude, pos.coords.longitude, h.lat, h.lon)}))
        .filter(h => h.m <= 200)
        .sort((a, b) => a.m - b.m)[0];
      if (!near) {
        msg.style.background = "#1b5e20";
        msg.style.color = "white";
        msg.textContent = "No reported hazards within 200 m";
        return;
      }
      msg.style.background = "#b71c1c";
      msg.style.color = "white";
      msg.textContent = "Warning: road damage " + Math.round(near.m) + " m away. " + near.place;
      if (!warned.has(near.id)) {
        warned.add(near.id);
        speechSynthesis.speak(new SpeechSynthesisUtterance("Caution. Road damage ahead."));
        if (navigator.vibrate) navigator.vibrate([400, 200, 400]);
      }
    }, err => { msg.textContent = "Location error: " + err.message; },
    {enableHighAccuracy: true});
  });
})();
</script>
"""


def save_report(image, place, lat, lon, hazards, level):
    PHOTOS.mkdir(exist_ok=True)
    photo = PHOTOS / f"{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
    cv2.imwrite(str(photo), image)
    with database() as db:
        db.execute(
            "INSERT INTO reports (created, place, lat, lon, hazards,"
            " severity, status, photo) VALUES (?,?,?,?,?,?,?,?)",
            (f"{datetime.now():%Y-%m-%d %H:%M}", place, lat, lon,
             hazards, level, STATUSES[0], photo.name),
        )
    st.success("Report saved.")


st.set_page_config(page_title="RoadSense AI", page_icon="🚧")
st.title("RoadSense AI")
st.write("Upload a road photo to find potholes and cracks, then report it.")

detect_tab, map_tab, drive_tab = st.tabs(
    ["Report a hazard", "Map and reports", "Drive mode"])

with detect_tab:
    upload = st.file_uploader("Road photo", type=["jpg", "jpeg", "png"])
    confidence = st.slider("Minimum confidence", 0.10, 0.90, 0.25, 0.05)

    if not MODEL_PATH.exists():
        st.warning("Put your trained best.pt file in the same folder as app.py.")
    elif upload:
        data = np.frombuffer(upload.getvalue(), np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            st.error("This file could not be read. Try another photo.")
            st.stop()

        result = load_model().predict(image, conf=confidence, verbose=False)[0]
        marked = result.plot()
        st.image(marked, channels="BGR", width="stretch")

        found = []
        for box in result.boxes:
                       name = "pothole" if len(result.names) == 1 else str(result.names[int(box.cls)]).lower().replace(" ", "_")
            w, h = box.xywhn[0][2:].tolist()
            found.append({"Hazard": name, "Confidence": round(float(box.conf), 2),
                          "Severity": severity(name, w * h)})

        if found:
            st.dataframe(found, hide_index=True)
            overall = max((f["Severity"] for f in found), key=LEVELS.get)
            hazards = ", ".join(sorted({f["Hazard"] for f in found}))
            st.subheader(f"Overall severity: {overall}")
        else:
            st.info("The model found nothing. If you can see a pothole, report it below.")
            overall, hazards = "Medium", "pothole (reported by user)"

        place = st.text_input("Road or landmark")
        lat, lon = 12.9716, 77.5946
        located = False
        if st.checkbox("Use my current location"):
            position = get_geolocation()
            if position and "coords" in position:
                lat = position["coords"]["latitude"]
                lon = position["coords"]["longitude"]
                located = True
            else:
                st.caption("Waiting for location. Allow access if asked.")
        left, right = st.columns(2)
        lat = left.number_input("Latitude", -90.0, 90.0, lat, format="%.6f")
        lon = right.number_input("Longitude", -180.0, 180.0, lon, format="%.6f")
        if not located:
            st.caption("Check the coordinates: the values shown first are only defaults.")

        if st.button("Save report", type="primary"):
            save_report(marked, place, lat, lon, hazards, overall)

with map_tab:
    with database() as db:
        reports = pd.read_sql("SELECT * FROM reports", db)

    if reports.empty:
        st.info("No reports yet. Save one from the first tab.")
    else:
        reports["rank"] = reports["severity"].map(LEVELS)
        reports = reports.sort_values(["rank", "created"], ascending=[False, True])
        colors = {"High": "#d62728", "Medium": "#ff9900", "Low": "#2ca02c"}
        reports["color"] = reports["severity"].map(colors)

        st.map(reports, latitude="lat", longitude="lon", color="color", size=30)
        st.caption("Red is high, orange is medium, green is low. Highest priority first.")
        st.dataframe(
            reports[["id", "severity", "status", "place", "hazards", "created"]],
            hide_index=True,
        )

        chosen = st.selectbox("Report number", reports["id"])
        row = reports[reports["id"] == chosen].iloc[0]
        if (PHOTOS / row["photo"]).exists():
            st.image(str(PHOTOS / row["photo"]), width=400)
        status = st.selectbox("Status", STATUSES, index=STATUSES.index(row["status"]),
                              key=f"status_{chosen}")
        if st.button("Update status"):
            with database() as db:
                db.execute("UPDATE reports SET status=? WHERE id=?",
                           (status, int(chosen)))
            st.rerun()

with drive_tab:
    st.write("Keep this page open with the screen on. You will be warned near reported damage.")
    with database() as db:
        active = pd.read_sql(
            "SELECT id, lat, lon, place FROM reports WHERE status != 'Fixed'", db)
    st.caption(f"{len(active)} unfixed reports loaded. Refresh the page to get new ones.")
    data = json.dumps(active.to_dict("records")).replace("<", "\\u003c")
    st.html(DRIVE_HTML.replace("__DATA__", data), unsafe_allow_javascript=True)
