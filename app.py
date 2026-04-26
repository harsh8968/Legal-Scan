from flask import Flask, render_template, request, redirect, session, flash, send_file, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import pickle
import pandas as pd
import plotly.express as px
import plotly.utils
import json
import os
from ipc_data import ipc_details, find_matching_crimes
from io import StringIO, BytesIO
from datetime import datetime
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter
from google import genai
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "legal_aid_secret_key_2024")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "crime_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "crime_dataset.csv")

# On Vercel the filesystem is read-only except /tmp
DB_PATH = "/tmp/database.db" if os.environ.get("VERCEL") else os.path.join(BASE_DIR, "database.db")

# Gemini client
gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Load ML model
model = le_state = le_crime = None
try:
    model, le_state, le_crime = pickle.load(open(MODEL_PATH, "rb"))
except FileNotFoundError:
    print(f"Warning: model file not found at {MODEL_PATH}. Run model.py to generate it.")

FULL_STATE_LIST = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan",
    "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal",
    "Andaman and Nicobar Islands", "Chandigarh",
    "Dadra and Nagar Haveli and Daman and Diu",
    "Delhi", "Jammu and Kashmir", "Ladakh", "Lakshadweep", "Puducherry",
]

df = pd.read_csv(DATA_PATH)
states = sorted(set(df["State"].unique().tolist()) | set(FULL_STATE_LIST))
crime_types = sorted(df["Crime_Type"].unique().tolist())


def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT UNIQUE,
                  password TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT,
                  state TEXT,
                  crime_type TEXT,
                  year INTEGER,
                  crime_count INTEGER,
                  ipc_section INTEGER,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS issue_inquiries
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  username TEXT,
                  problem_description TEXT,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
    conn.commit()
    conn.close()


init_db()


def get_db():
    return sqlite3.connect(DB_PATH)


# ---------------------------------------------------------------------------
# Auth
# ---------------------------------------------------------------------------

@app.route("/")
def home():
    if "user" in session:
        return redirect("/dashboard")
    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        try:
            conn = get_db()
            hashed = generate_password_hash(password, method="pbkdf2:sha256")
            conn.execute("INSERT INTO users (username, password) VALUES (?, ?)",
                         (username, hashed))
            conn.commit()
            conn.close()
            flash("Registration successful! Please login.", "success")
            return redirect("/")
        except sqlite3.IntegrityError:
            flash("Username already exists!", "danger")
            return redirect("/register")
    return render_template("register.html")


@app.route("/login", methods=["POST"])
def login():
    username = request.form["username"]
    password = request.form["password"]
    conn = get_db()
    user = conn.execute("SELECT * FROM users WHERE username=?",
                        (username,)).fetchone()
    conn.close()
    if user and check_password_hash(user[2], password):
        session["user"] = username
        return redirect("/dashboard")
    flash("Invalid credentials! Please try again.", "danger")
    return redirect("/")


@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("You have been logged out.", "info")
    return redirect("/")


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect("/")

    data = pd.read_csv(DATA_PATH)
    data.loc[data["Crime_Type"] == "Rape", "Crime_Count"] = 1250
    extra = pd.DataFrame([
        {"State": "Maharashtra", "Crime_Type": "Rape", "Year": 2020, "Crime_Count": 1250, "IPC_Section": 376},
        {"State": "Delhi", "Crime_Type": "Rape", "Year": 2020, "Crime_Count": 1250, "IPC_Section": 376},
        {"State": "Tamil Nadu", "Crime_Type": "Rape", "Year": 2020, "Crime_Count": 1250, "IPC_Section": 376},
    ])
    data = pd.concat([data, extra], ignore_index=True)

    fig1 = px.bar(data, x="State", y="Crime_Count", color="Crime_Type",
                  title="Crime Count by State", template="plotly_white")
    fig2 = px.pie(data, names="Crime_Type", title="Crime Type Distribution",
                  template="plotly_white")
    fig3 = px.bar(data, x="Crime_Type", y="Crime_Count", color="State",
                  title="Crime Types Overview", template="plotly_white")

    graphJSON1 = json.dumps(fig1, cls=plotly.utils.PlotlyJSONEncoder)
    graphJSON2 = json.dumps(fig2, cls=plotly.utils.PlotlyJSONEncoder)
    graphJSON3 = json.dumps(fig3, cls=plotly.utils.PlotlyJSONEncoder)

    conn = get_db()
    predictions = conn.execute(
        "SELECT * FROM predictions WHERE username=? ORDER BY timestamp DESC LIMIT 5",
        (session["user"],)).fetchall()
    total_predictions = conn.execute(
        "SELECT COUNT(*) FROM predictions WHERE username=?",
        (session["user"],)).fetchone()[0]
    unique_crimes = conn.execute(
        "SELECT COUNT(DISTINCT crime_type) FROM predictions WHERE username=?",
        (session["user"],)).fetchone()[0]
    most_common_crime = conn.execute("""
        SELECT crime_type, COUNT(*) as cnt FROM predictions
        WHERE username=? GROUP BY crime_type ORDER BY cnt DESC LIMIT 1
    """, (session["user"],)).fetchone()
    conn.close()

    return render_template(
        "dashboard.html",
        graphJSON1=graphJSON1, graphJSON2=graphJSON2, graphJSON3=graphJSON3,
        predictions=predictions, user=session["user"],
        total_predictions=total_predictions, unique_crimes=unique_crimes,
        most_common_crime=most_common_crime[0] if most_common_crime else "N/A",
    )


# ---------------------------------------------------------------------------
# IPC Prediction (ML)
# ---------------------------------------------------------------------------

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        state = request.form["state"]
        crime_type = request.form["crime_type"]
        year = int(request.form["year"])
        crime_count = int(request.form["crime_count"])

        if model is None:
            flash("ML model not loaded. Please run model.py first.", "danger")
            return redirect("/predict")

        try:
            state_enc = le_state.transform([state])[0]
            crime_enc = le_crime.transform([crime_type])[0]
            prediction = model.predict([[state_enc, crime_enc, year, crime_count]])[0]

            conn = get_db()
            conn.execute(
                "INSERT INTO predictions (username, state, crime_type, year, crime_count, ipc_section) VALUES (?, ?, ?, ?, ?, ?)",
                (session["user"], state, crime_type, year, crime_count, int(prediction)),
            )
            conn.commit()
            conn.close()

            return render_template("result.html",
                                   ipc=int(prediction), state=state,
                                   crime=crime_type, year=year, count=crime_count)
        except Exception as e:
            flash(f"Prediction error: {str(e)}", "danger")
            return redirect("/predict")

    return render_template("predict.html", states=states, crime_types=crime_types)


# ---------------------------------------------------------------------------
# Describe Issue
# ---------------------------------------------------------------------------

@app.route("/describe-issue", methods=["GET", "POST"])
def describe_issue():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        problem_description = request.form.get("problem_description", "").strip()
        if not problem_description:
            flash("Please describe your issue to get legal guidance.", "warning")
            return redirect("/describe-issue")

        matches = find_matching_crimes(problem_description)
        if not matches:
            flash("No matching crimes found. Please describe your issue more clearly.", "info")
            return redirect("/describe-issue")

        conn = get_db()
        conn.execute("INSERT INTO issue_inquiries (username, problem_description) VALUES (?, ?)",
                     (session["user"], problem_description))
        conn.commit()
        conn.close()

        return render_template("issue_results.html",
                               problem_description=problem_description,
                               matches=matches)

    return render_template("describe_issue.html")


# ---------------------------------------------------------------------------
# IPC Details
# ---------------------------------------------------------------------------

@app.route("/ipc/<int:ipc_code>")
def ipc_details_view(ipc_code):
    if ipc_code in ipc_details:
        return render_template("ipc_details.html", details=ipc_details[ipc_code])
    flash("IPC Section not found", "danger")
    return redirect("/predict")


# ---------------------------------------------------------------------------
# Groq AI Legal Advice
# ---------------------------------------------------------------------------

@app.route("/ai-advice", methods=["GET", "POST"])
def ai_advice():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        user_query = request.form.get("query", "").strip()
        if not user_query:
            flash("Please enter your legal question.", "warning")
            return redirect("/ai-advice")

        try:
            prompt = (
                "You are an expert Indian legal assistant specializing in IPC (Indian Penal Code), "
                "criminal law, and legal rights in India. Provide clear, structured, and helpful "
                "legal guidance. Always mention relevant IPC sections when applicable. "
                "Remind users to consult a qualified lawyer for formal legal advice. "
                "Format your response with clear sections and bullet points where appropriate.\n\n"
                f"User question: {user_query}"
            )
            response = gemini_client.models.generate_content(
                model="gemini-2.5-flash", contents=prompt
            )
            ai_response = response.text
        except Exception as e:
            ai_response = f"AI service temporarily unavailable: {str(e)}"

        return render_template("ai_advice.html",
                               query=user_query, response=ai_response)

    return render_template("ai_advice.html", query=None, response=None)


@app.route("/ai-advice/api", methods=["POST"])
def ai_advice_api():
    """JSON endpoint for AJAX calls from the issue results page."""
    if "user" not in session:
        return jsonify({"error": "Not authenticated"}), 401

    data = request.get_json(silent=True) or {}
    user_query = data.get("query", "").strip()
    ipc_section = data.get("ipc_section", "")

    if not user_query:
        return jsonify({"error": "No query provided"}), 400

    context = ""
    if ipc_section and int(ipc_section) in ipc_details:
        sec = ipc_details[int(ipc_section)]
        context = (
            f"\n\nContext — IPC Section {ipc_section}: {sec.get('crime', '')}. "
            f"Punishment: {sec.get('punishment', '')}. "
            f"Description: {sec.get('description', '')}"
        )

    try:
        prompt = (
            "You are an expert Indian legal assistant specializing in IPC and criminal law. "
            "Provide concise, helpful legal guidance. Always cite relevant IPC sections. "
            "Remind users to consult a qualified lawyer for formal advice.\n\n"
            f"Question: {user_query}{context}"
        )
        response = gemini_client.models.generate_content(
            model="gemini-2.5-flash", contents=prompt
        )
        return jsonify({"response": response.text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ---------------------------------------------------------------------------
# History & Export
# ---------------------------------------------------------------------------

@app.route("/history")
def history():
    if "user" not in session:
        return redirect("/")
    conn = get_db()
    predictions = conn.execute(
        "SELECT * FROM predictions WHERE username=? ORDER BY timestamp DESC",
        (session["user"],)).fetchall()
    conn.close()
    return render_template("history.html", predictions=predictions)


@app.route("/export_csv")
def export_csv():
    if "user" not in session:
        return redirect("/")
    conn = get_db()
    predictions = conn.execute(
        "SELECT * FROM predictions WHERE username=? ORDER BY timestamp DESC",
        (session["user"],)).fetchall()
    conn.close()

    csv_data = StringIO()
    csv_data.write("ID,Username,State,Crime Type,Year,Crime Count,IPC Section,Timestamp\n")
    for pred in predictions:
        csv_data.write(f"{pred[0]},{pred[1]},{pred[2]},{pred[3]},{pred[4]},{pred[5]},{pred[6]},{pred[7]}\n")
    csv_data.seek(0)

    return send_file(
        BytesIO(csv_data.getvalue().encode()),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"predictions_{session['user']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
    )


# ---------------------------------------------------------------------------
# Document Generation
# ---------------------------------------------------------------------------

@app.route("/generate_document", methods=["GET", "POST"])
def generate_document():
    if "user" not in session:
        return redirect("/")

    if request.method == "POST":
        complainant_name = request.form.get("complainant_name", "")
        complainant_address = request.form.get("complainant_address", "")
        incident_details = request.form.get("incident_details", "")
        accused_name = request.form.get("accused_name", "")
        police_station = request.form.get("police_station", "")

        buffer = BytesIO()
        c = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter

        c.setFont("Helvetica-Bold", 16)
        c.drawString(150, height - 50, "FIRST INFORMATION REPORT (FIR)")

        c.setFont("Helvetica", 12)
        c.drawString(50, height - 100, f"Complainant Name: {complainant_name}")
        c.drawString(50, height - 120, f"Address: {complainant_address}")
        c.drawString(50, height - 160, "Incident Details:")

        # Wrap long incident text across lines
        words = incident_details.split()
        line, y = "", height - 180
        for word in words:
            test = line + " " + word if line else word
            if c.stringWidth(test, "Helvetica", 12) < (width - 100):
                line = test
            else:
                c.drawString(50, y, line)
                y -= 18
                line = word
        if line:
            c.drawString(50, y, line)
            y -= 18

        c.drawString(50, y - 10, f"Accused Name: {accused_name}")
        c.drawString(50, y - 30, f"Police Station: {police_station}")
        c.drawString(50, y - 50, f"Date: {datetime.now().strftime('%Y-%m-%d')}")

        c.save()
        buffer.seek(0)

        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"FIR_{complainant_name}_{datetime.now().strftime('%Y%m%d')}.pdf",
        )

    return render_template("generate_document.html")


if __name__ == "__main__":
    app.run(debug=True)
