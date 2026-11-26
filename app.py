from flask import Flask, render_template, request, redirect, url_for, jsonify, abort
from flask_login import (
    LoginManager,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from bson import ObjectId
from datetime import datetime
from functools import wraps
import os

from db import users_collection, chats_collection
from models import User
from rag_pipeline import run_rag

from werkzeug.utils import secure_filename
from document_ingestion import ingest_file, ingest_url

import uuid
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from flask import Response
import time
from metrics import REQUEST_COUNT, ERROR_COUNT, REQUEST_LATENCY, intent_counter, confidence_gauge

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY")

UPLOAD_FOLDER = os.path.join(app.root_path, "static", "docs")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ============================
# LOGIN MANAGER
# ============================

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "patient_login"


@login_manager.user_loader
def load_user(user_id):
    user = users_collection.find_one({"_id": ObjectId(user_id)})
    return User(user) if user else None


# ============================
# ROLE DECORATOR (STAFF)
# ============================

def staff_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if not current_user.is_authenticated or current_user.role != "staff":
            abort(403)
        return f(*args, **kwargs)
    return decorated


# ============================
# ROLE SELECT
# ============================

@app.route("/")
def root():
    return render_template("role_select.html")


# ============================
# PATIENT LOGIN
# ============================

@app.route("/login/patient", methods=["GET", "POST"])
def patient_login():
    if request.method == "POST":
        user = users_collection.find_one({
            "username": request.form["username"]
        })

        if not user or user["password"] != request.form["password"]:
            return render_template(
                "login_patient.html",
                error="Invalid username or password"
            )

        if user["role"] not in ["patient", "staff"]:
            return render_template(
                "login_patient.html",
                error="Access denied"
            )

        login_user(User(user))
        return redirect(url_for("home"))

    return render_template("login_patient.html")


# ============================
# STAFF LOGIN
# ============================

@app.route("/login/staff", methods=["GET", "POST"])
def staff_login():
    if request.method == "POST":
        user = users_collection.find_one({
            "username": request.form["username"]
        })

        if not user or user["password"] != request.form["password"]:
            return render_template(
                "login_staff.html",
                error="Invalid staff credentials"
            )

        if user["role"] != "staff":
            return render_template(
                "login_staff.html",
                error="Staff access only"
            )

        login_user(User(user))
        return redirect(url_for("admin_dashboard"))

    return render_template("login_staff.html")


# ============================
# LOGOUT
# ============================

@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("root"))


# ============================
# PATIENT HOME (CHAT UI)
# ============================

@app.route("/home")
@login_required
def home():
    chats = list(
        chats_collection.find(
            {"user_id": ObjectId(current_user.id)}
        ).sort("created_at", 1)
    )

    return render_template("index.html", chats=chats)

# For metrics 
def handle_rag_query(user_msg: str, query_id: str):
    start_time = time.time()
    REQUEST_COUNT.inc()

    try:
        (
            answer,
            sources,
            retrieval_trace,
            confidence_score,
            confidence_level,
            intent
        ) = run_rag(
            user_msg,
            query_id=query_id
        )

        return {
            "answer": answer,
            "sources": sources,
            "retrieval_trace": retrieval_trace,
            "confidence_score": confidence_score,
            "confidence_level": confidence_level,
            "intent": intent
        }

    except Exception:
        ERROR_COUNT.inc()
        raise

    finally:
        REQUEST_LATENCY.observe(time.time() - start_time)

# ============================
# CHAT API
# ============================

@app.route("/chat", methods=["POST"])
@login_required
def chat():
    if current_user.role not in ["patient", "staff"]:
        abort(403)
    
    #  Supports JSON and form-submit
    data = request.get_json(silent=True)
    user_msg = ""

    if data:
        user_msg = data.get("message", "").strip()
    else:
        user_msg = request.form.get("message", "").strip()

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    # Step 1: Query - level lineage
    query_id = f"q_{uuid.uuid4().hex}"

    # Step 3; Store Retrieval Lineage in MongoDB
    result = handle_rag_query(user_msg, query_id)

    answer = result["answer"]
    sources = result["sources"]
    retrieval_trace = result["retrieval_trace"]
    confidence_score = result["confidence_score"]
    confidence_level = result["confidence_level"]
    intent = result["intent"]

    # 🔹 PROMETHEUS METRICS UPDATE
    intent_counter.labels(intent=intent).inc()
    confidence_gauge.labels(intent=intent).set(confidence_score)

    chats_collection.insert_one({
    "user_id": ObjectId(current_user.id),
    "query_id": query_id,
    "question": user_msg,
    "answer": answer,
    "sources": sources,
    "retrieval_trace": retrieval_trace,
    "confidence_score": confidence_score,
    "confidence_level": confidence_level,
    "intent": intent,
    "created_at": datetime.now(),   
})

    return jsonify({
    "answer": answer,
    "sources": sources,
    "confidence_score": confidence_score,
    "confidence_level": confidence_level,
    "intent": intent
})

# ============================
# CLEAR CHATS
# ============================

@app.route("/clear-chats", methods=["POST"])
@login_required
def clear_chats():
    if current_user.role != "patient":
        abort(403)

    chats_collection.delete_many(
        {"user_id": ObjectId(current_user.id)}
    )

    return jsonify({"status": "cleared"})


# ============================
# ADMIN DASHBOARD
# ============================

@app.route("/admin/dashboard")
@login_required
@staff_required
def admin_dashboard():
    total_users = users_collection.count_documents({})
    total_chats = chats_collection.count_documents({})

    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    today_chats = chats_collection.count_documents({
        "created_at": {"$gte": today}
    })

    thumbs_up = chats_collection.count_documents({"rating": "up"})
    thumbs_down = chats_collection.count_documents({"rating": "down"})

    docs_path = os.path.join(app.root_path, "static", "docs")
    doc_count = len(os.listdir(docs_path)) if os.path.exists(docs_path) else 0

    return render_template(
        "admin_dashboard.html",
        total_users=total_users,
        total_chats=total_chats,
        today_chats=today_chats,
        thumbs_up=thumbs_up,
        thumbs_down=thumbs_down,
        doc_count=doc_count,
    )

# ============================
# CREATE PATIENT (STAFF)
# ============================

@app.route("/admin/create-patient", methods=["GET", "POST"])
@login_required
@staff_required
def create_patient():
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"].strip()

        if not username or not password:
            return render_template(
                "create_patient.html",
                error="All fields are required"
            )

        if users_collection.find_one({"username": username}):
            return render_template(
                "create_patient.html",
                error="Username already exists"
            )

        users_collection.insert_one({
            "username": username,
            "password": password,
            "role": "patient"
        })

        return render_template(
            "create_patient.html",
            success="Patient account created successfully"
        )

    return render_template("create_patient.html")

# Upload documents

@app.route("/admin/upload-docs", methods=["GET", "POST"])
@login_required
@staff_required
def upload_docs():
    if request.method == "POST":

        file = request.files.get("document")
        url = request.form.get("url")

        try:
            if file and file.filename:
                filename = secure_filename(file.filename)
                path = os.path.join(UPLOAD_FOLDER, filename)
                file.save(path)

                count = ingest_file(path)
                msg = f"File indexed successfully ({count} chunks)"

            elif url:
                count = ingest_url(url)
                msg = f"URL indexed successfully ({count} chunks)"

            else:
                raise ValueError("No file or URL provided")

            return render_template("upload_docs.html", success=msg)

        except Exception as e:
            return render_template("upload_docs.html", error=str(e))

    return render_template("upload_docs.html")

# Admin Data Lineage
@app.route("/admin/lineage")
@login_required
@staff_required
def admin_lineage():
    # Fetch recent chats (latest first)
    chats = list(
        chats_collection.find({})
        .sort("created_at", -1)
        .limit(50)
    )

    return render_template(
        "admin_lineage.html",
        chats=chats
    )

# Prometheus URL to scrape
@app.route("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

@app.route("/admin/grafana")
@login_required
def admin_grafana():
    if current_user.role != "staff":
        abort(403)

    return render_template("admin_grafana.html")

# ============================
# RUN
# ============================

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

