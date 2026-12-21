"""
LOANWISE AI - Loan Approval Prediction (Flask + Gunicorn, single file)

Run locally :  python app.py
Render      :  gunicorn app:app          (Render sets PORT automatically)

Files needed next to this app.py:
    model.pickle        <- your trained DecisionTreeClassifier (scikit-learn 1.6.1)
    requirements.txt

Everything else (HTML, CSS, JS, SVG artwork, SQLite database) is created by this file.
"""

import glob
import json
import os
import pickle
import pickletools
import platform
import sqlite3
import sys
import traceback
import warnings
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from flask import Flask, jsonify, redirect, render_template, request, url_for
from jinja2 import DictLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("DB_PATH", os.path.join(BASE_DIR, "loanwise_history.db"))
MODEL_PATH_ENV = os.environ.get("MODEL_PATH", "")

# Currency symbol shown on the form labels (reference design uses the rupee sign).
# NOTE: the pickle does not store units. Enter amounts in the SAME units as the
# data the model was trained on.
CURRENCY = "\u20b9"

APPROVED_CLASS = 1  # verified from the tree: class 1 = approved (22% of training rows)

# --------------------------------------------------------------------------------------
# FEATURE SCHEMA  (names + order come from the pickle: model.feature_names_in_)
#
# The pickle holds ONLY the DecisionTreeClassifier - no encoder/scaler/pipeline - so the
# model expects numbers that were produced before training. The categorical codes below
# are scikit-learn LabelEncoder codes (alphabetical order of the original dataset text).
# They are consistent with the statistics stored in the tree (see "About" page), but the
# pickle cannot prove them: confirm them against `le.classes_` in your training notebook.
# --------------------------------------------------------------------------------------
ENCODINGS = {
    "person_gender": {"Male": 1, "Female": 0},
    "person_education": {"High School": 3, "Associate": 0, "Bachelor": 1, "Master": 4, "Doctorate": 2},
    "person_home_ownership": {"Rent": 3, "Own": 2, "Mortgage": 0, "Other": 1},
    "loan_intent": {
        "Personal": 4, "Education": 1, "Medical": 3,
        "Venture": 5, "Home Improvement": 2, "Debt Consolidation": 0,
    },
    "previous_loan_defaults_on_file": {"No": 0, "Yes": 1},
}

SPEC = {
    "person_age": dict(label="Age (years)", short="Age", kind="int", min=18, max=100, default=28, unit=" yrs"),
    "person_gender": dict(label="Gender", short="Gender", kind="cat", default="Male"),
    "person_education": dict(label="Education", short="Education", kind="cat", default="Bachelor"),
    "person_income": dict(label="Annual Income (%s)" % CURRENCY, short="Annual income", kind="float",
                          min=1, max=100000000, default=60000, step="any"),
    "person_emp_exp": dict(label="Employment Experience (years)", short="Experience", kind="int",
                           min=0, max=80, default=3, unit=" yrs"),
    "person_home_ownership": dict(label="Home Ownership", short="Home ownership", kind="cat", default="Rent"),
    "loan_amnt": dict(label="Loan Amount (%s)" % CURRENCY, short="Loan amount", kind="float",
                      min=1, max=100000000, default=12000, step="any"),
    "loan_intent": dict(label="Loan Intent", short="Loan intent", kind="cat", default="Personal"),
    "loan_int_rate": dict(label="Loan Interest Rate (%)", short="Interest rate", kind="float",
                          min=0, max=40, default=10.5, step="any", unit="%"),
    # The model stores this as a fraction (0.20); the form takes a percentage (20).
    "loan_percent_income": dict(label="Loan Percent Income (%)", short="Loan % of income", kind="float",
                                min=0, max=100, default=20, step="any", scale=0.01, unit="%"),
    "cb_person_cred_hist_length": dict(label="Credit History Length (years)", short="Credit history",
                                       kind="float", min=0, max=80, default=5, step="any", unit=" yrs"),
    "credit_score": dict(label="Credit Score", short="Credit score", kind="int", min=300, max=900, default=750),
    "previous_loan_defaults_on_file": dict(label="Previous Loan Defaults", short="Previous defaults",
                                           kind="cat", default="No"),
}
for _name, _map in ENCODINGS.items():
    SPEC[_name]["map"] = _map
    SPEC[_name]["options"] = list(_map.keys())

# Form layout (mirrors the reference screenshot). span = grid columns (of 4).
SECTIONS = [
    {"title": "1. Personal Information", "icon": "user",
     "fields": [("person_age", 1), ("person_gender", 1), ("person_education", 1), ("person_income", 1)]},
    {"title": "2. Employment & Financial Information", "icon": "briefcase",
     "fields": [("person_emp_exp", 1), ("person_home_ownership", 1), ("loan_amnt", 1), ("loan_intent", 1),
                ("loan_int_rate", 1), ("loan_percent_income", 1)]},
    {"title": "3. Credit History & Loan Details", "icon": "card",
     "fields": [("cb_person_cred_hist_length", 1), ("credit_score", 1), ("previous_loan_defaults_on_file", 2)]},
]
for _s in SECTIONS:
    _s["fields"] = [dict(SPEC[n], name=n, span=sp) for n, sp in _s["fields"]]

# --------------------------------------------------------------------------------------
# MODEL LOADING + DIAGNOSTICS (errors are reported, never hidden, never faked)
# --------------------------------------------------------------------------------------
MODEL = None
MODEL_INFO = None
DIAG = {
    "loaded": False, "model_file": None, "error": None, "traceback": None, "hint": None,
    "warnings": [], "pickle_sklearn_version": None, "runtime_sklearn_version": None,
    "numpy_version": np.__version__, "pandas_version": pd.__version__,
    "python_version": platform.python_version(),
}
try:
    import sklearn
    DIAG["runtime_sklearn_version"] = sklearn.__version__
except Exception as _e:  # pragma: no cover
    DIAG["error"] = "scikit-learn could not be imported: %r" % (_e,)


def find_model_file():
    if MODEL_PATH_ENV:
        return MODEL_PATH_ENV if os.path.isabs(MODEL_PATH_ENV) else os.path.join(BASE_DIR, MODEL_PATH_ENV)
    for name in ("model.pickle", "model.pkl", "model.sav", "model.joblib"):
        p = os.path.join(BASE_DIR, name)
        if os.path.isfile(p):
            return p
    found = sorted(glob.glob(os.path.join(BASE_DIR, "*.pickle")) + glob.glob(os.path.join(BASE_DIR, "*.pkl")))
    return found[0] if found else os.path.join(BASE_DIR, "model.pickle")


def read_pickle_sklearn_version(path):
    """Reads the scikit-learn version stored INSIDE the pickle without unpickling it."""
    try:
        with open(path, "rb") as fh:
            data = fh.read()
        nxt = False
        for op, arg, _pos in pickletools.genops(data):
            if isinstance(arg, str):
                if nxt:
                    return arg
                nxt = (arg == "_sklearn_version")
            elif not (op.name.endswith("PUT") or op.name == "MEMOIZE"):
                nxt = False
    except Exception:
        return None
    return None


def build_hint(err_text):
    pv, rv = DIAG["pickle_sklearn_version"], DIAG["runtime_sklearn_version"]
    parts = []
    if pv and rv and pv != rv:
        parts.append("The pickle was saved with scikit-learn %s but this server runs %s. Pin "
                     "scikit-learn==%s in requirements.txt (and use a Python version that has wheels for it)."
                     % (pv, rv, pv))
    if err_text and "positional argument" in err_text:
        parts.append("This TypeError raised inside sklearn.tree._tree.Tree is a scikit-learn version mismatch "
                     "between the machine that saved the pickle and the one loading it.")
    if err_text and "No such file" in err_text:
        parts.append("Put your pickle next to app.py and name it model.pickle (or set the MODEL_PATH env var).")
    return " ".join(parts) or None


def load_model():
    global MODEL, MODEL_INFO
    path = find_model_file()
    DIAG["model_file"] = os.path.basename(path)
    DIAG["pickle_sklearn_version"] = read_pickle_sklearn_version(path) if os.path.isfile(path) else None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with open(path, "rb") as fh:
                model = pickle.load(fh)
        DIAG["warnings"] = ["%s: %s" % (w.category.__name__, str(w.message).split("\n")[0]) for w in caught]

        if not hasattr(model, "predict") or not hasattr(model, "tree_"):
            raise TypeError("The pickle contains %s, not a fitted DecisionTreeClassifier." % type(model).__name__)
        names = list(getattr(model, "feature_names_in_", []))
        if names and set(names) != set(SPEC):
            raise ValueError("Feature mismatch. Model expects %s; the app provides %s. Missing in app: %s; "
                             "unexpected in app: %s." % (names, list(SPEC), sorted(set(names) - set(SPEC)),
                                                         sorted(set(SPEC) - set(names))))
        if model.n_features_in_ != len(SPEC):
            raise ValueError("Model expects %d features, the form provides %d." % (model.n_features_in_, len(SPEC)))
        MODEL = model
        MODEL_INFO = describe_model(model)
        DIAG["loaded"] = True
        if DIAG["pickle_sklearn_version"] != DIAG["runtime_sklearn_version"]:
            DIAG["hint"] = build_hint(None)
    except Exception as exc:
        MODEL = None
        DIAG["loaded"] = False
        DIAG["error"] = "%s: %s" % (type(exc).__name__, exc)
        DIAG["traceback"] = traceback.format_exc()
        DIAG["hint"] = build_hint(DIAG["error"])
        print("[LOANWISE] MODEL LOAD FAILED\n" + DIAG["traceback"], file=sys.stderr, flush=True)
        if DIAG["hint"]:
            print("[LOANWISE] HINT: " + DIAG["hint"], file=sys.stderr, flush=True)
    else:
        print("[LOANWISE] model loaded: %s (pickle sklearn %s, runtime sklearn %s)"
              % (DIAG["model_file"], DIAG["pickle_sklearn_version"], DIAG["runtime_sklearn_version"]),
              flush=True)


def fmt_num(x):
    s = ("%.2f" % x).rstrip("0").rstrip(".")
    return s


def split_question(name, thr):
    spec = SPEC[name]
    if spec["kind"] == "cat":
        left = [k for k, c in spec["map"].items() if c <= thr]
        right = [k for k, c in spec["map"].items() if c > thr]
        if len(left) == 1:
            return "%s = %s?" % (spec["short"], left[0])
        if len(right) == 1:
            return "%s \u2260 %s?" % (spec["short"], right[0])
        return "%s in {%s}?" % (spec["short"], ", ".join(left))
    val = thr / spec.get("scale", 1)
    return "%s \u2264 %s%s?" % (spec["short"], fmt_num(val), spec.get("unit", ""))


def describe_model(model):
    t = model.tree_
    leaf = t.children_left == -1
    vals = t.value[leaf, 0, :]
    pure = bool(np.all(np.isclose(vals.max(axis=1) / vals.sum(axis=1), 1.0)))
    names = list(model.feature_names_in_)
    imp = sorted(zip(names, model.feature_importances_), key=lambda z: -z[1])
    return {
        "criterion": model.criterion, "depth": int(model.get_depth()), "nodes": int(t.node_count),
        "leaves": int(model.get_n_leaves()), "n_train": int(t.n_node_samples[0]),
        "n_features": int(model.n_features_in_), "all_leaves_pure": pure,
        "importances": [dict(name=n, label=SPEC[n]["label"], kind=SPEC[n]["kind"], value=float(v),
                             pct=round(float(v) * 100, 1)) for n, v in imp],
    }


def wrap2(text, width=24):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return lines[:3]


def tree_layout(max_depth=2, width=860):
    """Top levels of the REAL tree, laid out for the About-page SVG."""
    if MODEL is None:
        return None
    t = MODEL.tree_
    names = list(MODEL.feature_names_in_)
    nodes, edges = [], []

    def class_label(nid):
        return "Approved" if int(np.argmax(t.value[nid, 0])) == list(MODEL.classes_).index(APPROVED_CLASS) \
            else "Not Approved"

    def rec(nid, depth, x0, x1, parent=None, edge=""):
        cx, cy = (x0 + x1) / 2.0, 44 + depth * 118
        is_leaf = t.children_left[nid] == -1
        if is_leaf:
            kind, label = "leaf", class_label(nid)
        elif depth == max_depth:
            kind, label = "more", "more splits \u2026"
        else:
            kind, label = "split", split_question(names[t.feature[nid]], t.threshold[nid])
        nodes.append(dict(x=cx, y=cy, kind=kind, lines=wrap2(label), good=(kind == "leaf" and label == "Approved")))
        if parent:
            edges.append(dict(x1=parent[0], y1=parent[1] + 24, x2=cx, y2=cy - 24, label=edge,
                              lx=(parent[0] + cx) / 2, ly=(parent[1] + cy) / 2))
        if kind == "split":
            mid = (x0 + x1) / 2.0
            rec(t.children_left[nid], depth + 1, x0, mid, (cx, cy), "Yes")
            rec(t.children_right[nid], depth + 1, mid, x1, (cx, cy), "No")

    rec(0, 0, 0, width)
    return {"nodes": nodes, "edges": edges, "w": width, "h": 44 + max_depth * 118 + 50}


# --------------------------------------------------------------------------------------
# INPUT VALIDATION + PREDICTION
# --------------------------------------------------------------------------------------
def parse_inputs(payload):
    """Returns (ui_values, model_values, errors)."""
    ui, clean, errors = {}, {}, {}
    for name, spec in SPEC.items():
        raw = payload.get(name)
        if raw is None or (isinstance(raw, str) and raw.strip() == ""):
            errors[name] = "%s is required." % spec["label"].split(" (")[0]
            continue
        if spec["kind"] == "cat":
            raw = str(raw).strip()
            if raw not in spec["map"]:
                errors[name] = "Please choose a valid option."
                continue
            ui[name] = raw
            clean[name] = float(spec["map"][raw])
            continue
        try:
            val = float(str(raw).replace(",", "").strip())
        except ValueError:
            errors[name] = "Enter a valid number."
            continue
        if not np.isfinite(val):
            errors[name] = "Enter a valid number."
            continue
        if spec["kind"] == "int" and val != int(val):
            errors[name] = "Enter a whole number."
            continue
        if val < spec["min"] or val > spec["max"]:
            errors[name] = "Enter a value between %s and %s." % (fmt_num(spec["min"]), fmt_num(spec["max"]))
            continue
        ui[name] = int(val) if spec["kind"] == "int" else val
        clean[name] = val * spec.get("scale", 1)
    if not errors:
        age = ui["person_age"]
        if ui["person_emp_exp"] > age:
            errors["person_emp_exp"] = "Employment experience cannot be greater than age."
        if ui["cb_person_cred_hist_length"] > age:
            errors["cb_person_cred_hist_length"] = "Credit history cannot be longer than age."
    return ui, clean, errors


def predict(ui, clean):
    cols = list(MODEL.feature_names_in_)
    X = pd.DataFrame([[clean[c] for c in cols]], columns=cols, dtype="float64")
    if X.shape != (1, MODEL.n_features_in_):
        raise ValueError("Input shape %s does not match model (1, %d)." % (X.shape, MODEL.n_features_in_))
    pred = int(MODEL.predict(X)[0])
    approved = pred == APPROVED_CLASS

    probability = None
    if hasattr(MODEL, "predict_proba"):
        probs = MODEL.predict_proba(X)[0]
        probability = float(probs[list(MODEL.classes_).index(pred)])

    # Decision path: the actual splits this application went through in the tree
    t = MODEL.tree_
    path = []
    for nid in MODEL.decision_path(X).indices:
        if t.children_left[nid] == -1:
            continue
        name = cols[t.feature[nid]]
        spec, thr = SPEC[name], t.threshold[nid]
        went_left = X.iloc[0, t.feature[nid]] <= thr
        if spec["kind"] == "cat":
            path.append("%s is %s" % (spec["short"], ui[name]))
        else:
            path.append("%s%s %s %s%s" % (
                spec["short"] + " ", ("%s%s" % (fmt_num(ui[name]), spec.get("unit", ""))),
                "\u2264" if went_left else ">", fmt_num(thr / spec.get("scale", 1)), spec.get("unit", "")))
    return approved, probability, path


# --------------------------------------------------------------------------------------
# SQLITE HISTORY
# --------------------------------------------------------------------------------------
def db():
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    return con


def init_db():
    with db() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            status TEXT NOT NULL,
            probability REAL,
            inputs_json TEXT NOT NULL,
            search_blob TEXT NOT NULL)""")


def save_prediction(ui, approved, probability):
    now = datetime.now(timezone.utc).replace(microsecond=0)
    status = "approved" if approved else "rejected"
    display = {k: ui[k] for k in SPEC}
    blob = " ".join([status, "approved" if approved else "not approved", now.isoformat()]
                    + [str(v) for v in display.values()]).lower()
    with db() as con:
        con.execute("INSERT INTO predictions (created_at, status, probability, inputs_json, search_blob) "
                    "VALUES (?,?,?,?,?)", (now.isoformat().replace("+00:00", "Z"), status, probability,
                                           json.dumps(display), blob))


def history_rows(q, status):
    sql, args = "SELECT * FROM predictions WHERE 1=1", []
    if status in ("approved", "rejected"):
        sql += " AND status = ?"
        args.append(status)
    for term in (q or "").lower().split():
        sql += " AND search_blob LIKE ?"
        args.append("%" + term + "%")
    sql += " ORDER BY id DESC LIMIT 500"
    with db() as con:
        rows = con.execute(sql, args).fetchall()
        total = con.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
    out = []
    for r in rows:
        d = json.loads(r["inputs_json"])
        out.append(dict(id=r["id"], created_at=r["created_at"], status=r["status"],
                        probability=r["probability"], inputs=d,
                        details=[(SPEC[k]["label"], d.get(k)) for k in SPEC]))
    return out, total


# --------------------------------------------------------------------------------------
# FLASK APP
# --------------------------------------------------------------------------------------
app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False
load_model()
init_db()


@app.context_processor
def inject_globals():
    return {
        "year": datetime.now().year,
        "model_ok": DIAG["loaded"],
        "n_features": MODEL_INFO["n_features"] if MODEL_INFO else len(SPEC),
        "currency": CURRENCY,
    }


@app.route("/")
def home():
    return render_template("home.html", page="home")


@app.route("/predict")
def predict_page():
    return render_template("predict.html", page="predict", sections=SECTIONS, diag=DIAG,
                           pure=bool(MODEL_INFO and MODEL_INFO["all_leaves_pure"]))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if MODEL is None:
        return jsonify(error="The model could not be loaded on the server.", diagnostics=DIAG["error"],
                       hint=DIAG["hint"]), 503
    payload = request.get_json(silent=True) or request.form.to_dict()
    ui, clean, errors = parse_inputs(payload)
    if errors:
        return jsonify(error="Please correct the highlighted fields.", errors=errors), 400
    try:
        approved, probability, path = predict(ui, clean)
    except Exception as exc:
        print("[LOANWISE] prediction failed\n" + traceback.format_exc(), file=sys.stderr, flush=True)
        return jsonify(error="Prediction failed: %s" % exc), 500
    try:
        save_prediction(ui, approved, probability)
    except Exception:
        print("[LOANWISE] could not save history\n" + traceback.format_exc(), file=sys.stderr, flush=True)
    return jsonify(
        approved=approved,
        label="Loan Approved" if approved else "Loan Not Approved",
        message=("Based on the details provided, the model predicts this application would be approved."
                 if approved else
                 "Based on the details provided, the model predicts this application would not be approved."),
        probability=probability,
        probability_pure=bool(MODEL_INFO["all_leaves_pure"]),
        path=path[:8], path_total=len(path),
    )


@app.route("/history")
def history():
    q = request.args.get("q", "").strip()
    status = request.args.get("status", "all")
    rows, total = history_rows(q, status)
    return render_template("history.html", page="history", rows=rows, total=total, q=q, status=status)


@app.route("/history/clear", methods=["POST"])
def history_clear():
    with db() as con:
        con.execute("DELETE FROM predictions")
    return redirect(url_for("history"))


@app.route("/about")
def about():
    return render_template("about.html", page="about", info=MODEL_INFO, diag=DIAG, tree=tree_layout(),
                           encodings=ENCODINGS, spec=SPEC)


@app.route("/health")
def health():
    body = {k: DIAG[k] for k in ("loaded", "model_file", "error", "hint", "warnings", "pickle_sklearn_version",
                                 "runtime_sklearn_version", "numpy_version", "pandas_version", "python_version")}
    return jsonify(body), (200 if DIAG["loaded"] else 503)


@app.errorhandler(404)
def not_found(_e):
    return render_template("notfound.html", page="none"), 404


# --------------------------------------------------------------------------------------
# TEMPLATES (HTML + CSS + JS live here so the project stays a single Python file)
# --------------------------------------------------------------------------------------
T = {}

T["macros.html"] = r"""
{% macro ic(n, cls='') %}<svg class="ic {{ cls }}" aria-hidden="true"><use href="#ic-{{ n }}"/></svg>{% endmacro %}
{% macro art(n, cls='', dp=14) %}<div class="float {{ cls }}" style="--dp:{{ dp }}" aria-hidden="true"><svg><use href="#a-{{ n }}" width="100%" height="100%"/></svg></div>{% endmacro %}
"""

T["base.html"] = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{% block title %}LOANWISE AI \u2013 Smart Loan Decisions, Better Tomorrow{% endblock %}</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 24 24%27%3E%3Crect width=%2724%27 height=%2724%27 rx=%275%27 fill=%27%23243B2F%27/%3E%3Cpath d=%27M3 20h18M6 16v-6M10 16v-6M14 16v-6M18 16v-6M12 3 3 8h18z%27 stroke=%27%23C5A46D%27 stroke-width=%271.6%27 fill=%27none%27/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{
  --forest:#243B2F; --sage:#6F8061; --gold:#C5A46D; --ivory:#F3EBDD;
  --forest-deep:#16261D; --forest-ink:#0E1912; --gold-light:#E4CF9E; --gold-deep:#9C7D45;
  --ivory-2:#FAF5EA; --sage-light:#A8B896; --clay:#C07A66;
  --line:rgba(197,164,109,.38); --font:'Poppins','Segoe UI',system-ui,-apple-system,Roboto,Arial,sans-serif;
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:var(--font);color:var(--ivory);background:var(--forest-ink);min-height:100vh;display:flex;flex-direction:column;overflow-x:hidden;-webkit-font-smoothing:antialiased}
a{color:inherit;text-decoration:none}
.ic{width:1.15em;height:1.15em;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round;flex:none;vertical-align:-.2em}

/* ---------- cinematic background ---------- */
.bg{position:fixed;inset:0;z-index:-2;overflow:hidden;background:var(--forest-ink)}
.bg canvas{position:absolute;inset:0;width:100%;height:100%;display:block}
.bg .veil{position:absolute;inset:0;background:
  radial-gradient(ellipse 55% 60% at 50% 38%,rgba(8,22,15,.55),rgba(8,22,15,.18) 70%,transparent),
  linear-gradient(180deg,rgba(8,22,15,.30),rgba(8,22,15,0) 40%,rgba(8,22,15,.45))}
.bg .glow{position:absolute;border-radius:50%;filter:blur(40px);background:radial-gradient(circle,rgba(197,164,109,.35),transparent 70%);animation:pulse 7s ease-in-out infinite}
.bg .g1{width:340px;height:340px;left:-80px;bottom:6%}
.bg .g2{width:380px;height:380px;right:-100px;bottom:2%;animation-delay:2s}
.bg .g3{width:260px;height:260px;left:42%;top:-90px;opacity:.5;animation-delay:4s}
.bk{position:absolute;width:var(--s);height:var(--s);border-radius:50%;background:radial-gradient(circle,#F3DFA8 0%,rgba(197,164,109,.5) 40%,rgba(197,164,109,0) 72%);opacity:0;animation:twinkle var(--t) ease-in-out var(--d) infinite}
@keyframes twinkle{0%,100%{opacity:0;transform:translateY(0) scale(.7)}50%{opacity:.85;transform:translateY(-18px) scale(1.1)}}
@keyframes pulse{0%,100%{opacity:.55}50%{opacity:1}}

/* ---------- header / footer ---------- */
.topbar{background:linear-gradient(180deg,rgba(22,38,29,.96),rgba(30,48,38,.88));border-bottom:1px solid var(--line);backdrop-filter:blur(10px);position:sticky;top:0;z-index:50}
.topbar .in{max-width:1240px;margin:0 auto;padding:14px 28px;display:flex;align-items:center;gap:26px}
.brand{display:flex;align-items:center;gap:12px}
.brand .logo{width:40px;height:40px;color:var(--gold)}
.brand b{display:block;font-size:1.28rem;font-weight:700;letter-spacing:.06em;line-height:1.1;color:var(--ivory)}
.brand small{display:block;font-size:.7rem;color:rgba(243,235,221,.82);margin-top:2px}
.nav{display:flex;gap:6px;margin-left:auto;margin-right:auto}
.nav a{padding:8px 16px;border-radius:999px;font-size:.86rem;font-weight:500;color:rgba(243,235,221,.8);transition:.25s;border:1px solid transparent}
.nav a:hover{color:var(--gold-light);border-color:var(--line)}
.nav a.on{color:var(--forest);background:linear-gradient(135deg,var(--gold-light),var(--gold));font-weight:600}
.powered{display:flex;align-items:center;gap:10px;border:1px solid var(--gold);border-radius:10px;padding:7px 14px;background:rgba(36,59,47,.55);box-shadow:0 0 18px rgba(197,164,109,.18)}
.powered .ic{width:26px;height:26px;color:var(--gold)}
.powered small{display:block;font-size:.62rem;color:rgba(243,235,221,.75);line-height:1.1}
.powered b{font-size:.8rem;font-weight:600;color:var(--ivory)}
.foot{margin-top:auto;background:linear-gradient(180deg,rgba(30,48,38,.88),rgba(22,38,29,.96));border-top:1px solid var(--line);text-align:center;padding:14px;font-size:.78rem;color:rgba(243,235,221,.85)}

/* ---------- layout ---------- */
.stage{position:relative;flex:1;width:100%;max-width:1240px;margin:0 auto;padding:30px 28px 40px;animation:pageIn .55s ease both}
body.leaving .stage{animation:pageOut .2s ease forwards}
@keyframes pageIn{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes pageOut{to{opacity:0;transform:translateY(-8px)}}
.center{text-align:center}
.gold{color:var(--gold)}
.pill{display:inline-block;font-size:.66rem;font-weight:600;letter-spacing:.14em;color:var(--gold-light);border:1px solid var(--gold);padding:3px 14px;border-radius:999px;background:rgba(36,59,47,.7)}
h1.big{font-size:clamp(2rem,4.4vw,3.2rem);font-weight:700;line-height:1.15;margin:10px 0 8px;letter-spacing:-.01em;color:var(--ivory);text-shadow:0 4px 24px rgba(0,0,0,.45)}
.sub{font-size:.98rem;color:rgba(243,235,221,.92);line-height:1.65}
.trust{list-style:none;display:flex;gap:30px;justify-content:center;flex-wrap:wrap;margin:16px 0 26px;font-size:.78rem;font-weight:500}
.trust li{display:flex;align-items:center;gap:8px}
.trust .ic{color:var(--gold);width:1.35em;height:1.35em}

.glass{background:linear-gradient(160deg,rgba(36,59,47,.80),rgba(18,31,24,.86));border:1px solid var(--line);border-radius:16px;backdrop-filter:blur(12px);box-shadow:0 18px 44px rgba(0,0,0,.4),0 0 0 1px rgba(197,164,109,.06) inset,0 0 26px rgba(197,164,109,.10);transition:box-shadow .3s,transform .3s,border-color .3s}
.glass:hover{border-color:rgba(197,164,109,.7);box-shadow:0 22px 50px rgba(0,0,0,.45),0 0 34px rgba(197,164,109,.22)}

.btn{display:inline-flex;align-items:center;justify-content:center;gap:10px;font-family:var(--font);font-weight:600;font-size:.95rem;border-radius:10px;padding:13px 26px;cursor:pointer;border:1px solid transparent;transition:transform .2s,box-shadow .25s,filter .2s}
.btn.gold{color:var(--forest-deep);background:linear-gradient(135deg,#E4CF9E 0%,#C5A46D 45%,#A98848 100%);box-shadow:0 8px 22px rgba(197,164,109,.35),0 0 0 1px rgba(255,255,255,.25) inset}
.btn.gold:hover{transform:translateY(-2px);box-shadow:0 12px 30px rgba(197,164,109,.55);filter:brightness(1.05)}
.btn.gold:active{transform:translateY(0) scale(.98)}
.btn.line{color:var(--forest);background:var(--ivory-2);border-color:rgba(36,59,47,.35)}
.btn.line:hover{transform:translateY(-2px);box-shadow:0 8px 20px rgba(36,59,47,.2);border-color:var(--forest)}
.btn.ghost{color:var(--ivory);border-color:var(--line);background:rgba(36,59,47,.5)}
.btn.ghost:hover{border-color:var(--gold);color:var(--gold-light);transform:translateY(-2px)}
.btn[disabled]{opacity:.7;cursor:wait;transform:none}
.spin{width:18px;height:18px;border:2.5px solid rgba(22,38,29,.3);border-top-color:var(--forest-deep);border-radius:50%;animation:rot .7s linear infinite}
@keyframes rot{to{transform:rotate(360deg)}}

/* ---------- floating illustrations ---------- */
.float{position:absolute;pointer-events:none;z-index:3;filter:drop-shadow(0 14px 18px rgba(0,0,0,.5));animation:floaty 6.5s ease-in-out infinite;--r:0deg;translate:calc(var(--mx,0)*var(--dp,14)*1px) calc(var(--my,0)*var(--dp,14)*1px);transition:translate .3s ease-out}
.float svg{width:100%;height:100%;display:block;overflow:visible}
@keyframes floaty{0%,100%{transform:translateY(0) rotate(var(--r))}50%{transform:translateY(-14px) rotate(calc(var(--r) + 3deg))}}

/* ---------- home ---------- */
.hero{position:relative;text-align:center;padding:46px 0 24px;min-height:430px}
.hero .sub{max-width:640px;margin:0 auto}
.hero .chip{display:inline-flex;align-items:center;gap:10px;margin:22px 0 28px;padding:9px 18px;border:1px solid var(--line);border-radius:12px;background:rgba(36,59,47,.6);font-size:.85rem}
.hero .chip .ic{color:var(--gold);width:1.5em;height:1.5em}
.hero .a1{width:104px;height:104px;left:2%;top:20px;--r:-8deg}
.hero .a2{width:140px;height:170px;left:11%;top:200px;--r:-12deg;animation-delay:1s}
.hero .a3{width:104px;height:104px;left:1%;top:300px;animation-delay:2s}
.hero .a4{width:160px;height:150px;right:7%;top:6px;--r:5deg;animation-delay:.5s}
.hero .a5{width:110px;height:110px;right:2%;top:190px;animation-delay:1.6s;--r:8deg}
.hero .a6{width:180px;height:116px;right:10%;top:300px;--r:-10deg;animation-delay:2.4s}
.cards3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:20px;margin-top:26px}
.fcard{padding:26px 24px;position:relative}
.fcard:hover{transform:translateY(-6px)}
.fcard .badge{width:50px;height:50px;border-radius:14px;display:grid;place-items:center;border:1px solid var(--gold);background:rgba(197,164,109,.12);color:var(--gold);margin-bottom:16px;font-size:1.4rem}
.fcard h3{font-size:1.08rem;font-weight:600;margin-bottom:8px;color:var(--gold-light)}
.fcard p{font-size:.88rem;line-height:1.65;color:rgba(243,235,221,.88)}

/* ---------- predict ---------- */
.phero{position:relative;text-align:center;padding-top:6px}
.phero .a1{width:84px;height:84px;left:-6px;top:-8px;--r:-8deg}
.phero .a2{width:112px;height:136px;left:60px;top:64px;--r:-14deg;animation-delay:1s}
.phero .a3{width:92px;height:92px;left:-22px;top:150px;animation-delay:2s}
.phero .a4{width:130px;height:122px;right:34px;top:-6px;--r:5deg;animation-delay:.5s}
.phero .a5{width:92px;height:92px;right:-8px;top:128px;animation-delay:1.6s;--r:8deg}
.pgrid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(0,1fr);gap:22px;align-items:start;position:relative}
.card.ivory{background:linear-gradient(180deg,var(--ivory-2),var(--ivory));color:var(--forest);border-radius:16px;padding:26px 28px 22px;box-shadow:0 22px 50px rgba(0,0,0,.45),0 0 0 1px rgba(197,164,109,.5),0 0 30px rgba(197,164,109,.18)}
.sec{margin-bottom:20px}
.sec h2{display:flex;align-items:center;gap:10px;font-size:1rem;font-weight:700;color:var(--forest);margin-bottom:12px}
.sec h2 .ic{width:1.3em;height:1.3em}
.fgrid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px 14px}
.fgrid{align-items:end}.fld{display:flex;flex-direction:column;justify-content:flex-end}
.fld label{display:block;font-size:.72rem;font-weight:500;color:rgba(36,59,47,.85);margin-bottom:5px}
.fld input,.fld select{width:100%;font-family:var(--font);font-size:.86rem;color:var(--forest);background:#FBF7EE;border:1px solid rgba(36,59,47,.28);border-radius:8px;padding:10px 12px;outline:none;transition:border-color .2s,box-shadow .2s;appearance:auto}
.fld select{cursor:pointer}
.fld input:hover,.fld select:hover{border-color:var(--sage)}
.fld input:focus,.fld select:focus{border-color:var(--gold-deep);box-shadow:0 0 0 3px rgba(197,164,109,.35)}
.fld.bad input,.fld.bad select{border-color:#B5503C;background:#FBEDE6}
.fld .err{display:none;font-size:.7rem;color:#9A3B28;margin-top:4px;font-weight:500}
.fld.bad .err{display:block}
.actions{display:grid;grid-template-columns:1fr 1.5fr;gap:14px;margin:8px 0 12px}
.safe{display:flex;align-items:center;justify-content:center;gap:8px;font-size:.72rem;color:rgba(36,59,47,.78)}
.formerr{display:none;margin-bottom:14px;padding:10px 14px;border-radius:10px;background:#F7E3DA;border:1px solid #D9A18F;color:#7A2E1D;font-size:.82rem}
.formerr.show{display:block}

.result{padding:20px 22px 18px;margin-bottom:16px}
.result h2,.how h2{display:flex;align-items:center;gap:10px;font-size:.98rem;font-weight:600;color:var(--gold-light);margin-bottom:14px}
.verdict{display:flex;align-items:center;gap:18px;padding:18px;border-radius:12px;border:1px solid var(--line);background:linear-gradient(135deg,rgba(111,128,97,.28),rgba(36,59,47,.5))}
.ring{width:92px;height:92px;flex:none;border-radius:50%;display:grid;place-items:center;border:5px solid var(--sage-light);box-shadow:0 0 0 4px rgba(168,184,150,.18),0 0 28px rgba(168,184,150,.4);color:var(--sage-light)}
.ring svg{width:50px;height:50px;fill:none;stroke:currentColor;stroke-width:3.4;stroke-linecap:round;stroke-linejoin:round}
.ring svg path{stroke-dasharray:60;stroke-dashoffset:60;animation:draw .7s .3s ease forwards}
@keyframes draw{to{stroke-dashoffset:0}}
.verdict h3{font-size:1.5rem;font-weight:700;color:var(--sage-light);line-height:1.2}
.verdict p{font-size:.84rem;color:rgba(243,235,221,.92);margin-top:4px;line-height:1.5}
.verdict.no{background:linear-gradient(135deg,rgba(192,122,102,.22),rgba(36,59,47,.5))}
.verdict.no .ring{border-color:var(--clay);color:var(--clay);box-shadow:0 0 0 4px rgba(192,122,102,.16),0 0 28px rgba(192,122,102,.35)}
.verdict.no h3{color:#E0A491}
.verdict.idle .ring{border-color:var(--line);color:var(--gold);box-shadow:none;border-style:dashed}
.verdict.idle h3{color:var(--gold-light);font-size:1.25rem}
.pop-in{animation:popIn .6s cubic-bezier(.2,.9,.3,1.2) both}
@keyframes popIn{from{opacity:0;transform:scale(.92) translateY(10px)}to{opacity:1;transform:none}}
.conf{margin:16px 0 12px}
.conf .row{display:flex;justify-content:space-between;align-items:center;font-size:.82rem;margin-bottom:7px}
.conf .row span.l{display:flex;align-items:center;gap:6px;color:rgba(243,235,221,.92)}
.conf .row b{color:var(--gold-light);font-size:.92rem}
.bar{height:11px;border-radius:999px;background:rgba(243,235,221,.14);overflow:hidden;box-shadow:0 0 0 1px rgba(197,164,109,.25) inset}
.bar i{display:block;height:100%;width:0;border-radius:999px;background:linear-gradient(90deg,var(--gold-deep),var(--gold),var(--gold-light));box-shadow:0 0 14px rgba(197,164,109,.7);transition:width 1.1s cubic-bezier(.2,.8,.2,1)}
.conf small{display:block;margin-top:6px;font-size:.68rem;color:rgba(243,235,221,.7);line-height:1.45}
.note{display:flex;gap:10px;align-items:flex-start;border:1px solid var(--gold);border-radius:10px;padding:10px 13px;font-size:.76rem;line-height:1.5;color:rgba(243,235,221,.95);background:rgba(36,59,47,.55)}
.note .ic{color:var(--gold);margin-top:2px}
details.why{margin-top:12px;font-size:.78rem}
details.why summary{cursor:pointer;color:var(--gold-light);font-weight:500;list-style:none;display:flex;align-items:center;gap:6px}
details.why summary::-webkit-details-marker{display:none}
details.why ol{margin:10px 0 0 4px;padding-left:20px;color:rgba(243,235,221,.9);line-height:1.7}
.alert{border:1px solid #D9A18F;background:rgba(192,122,102,.16);border-radius:10px;padding:12px 14px;font-size:.78rem;line-height:1.55;color:#F2D3C8}
.alert code{font-size:.72rem;word-break:break-word}
.how{padding:18px 22px}
.how .body{display:flex;align-items:center;gap:16px}
.how p{font-size:.78rem;line-height:1.65;color:rgba(243,235,221,.9)}
.how svg.tree{width:150px;flex:none}
.strip{margin-top:22px;display:grid;grid-template-columns:repeat(4,minmax(0,1fr));padding:16px 8px}
.strip div{display:flex;align-items:center;gap:12px;padding:2px 20px;border-right:1px solid rgba(197,164,109,.25);font-size:.78rem}
.strip div:last-child{border:0}
.strip .ic{width:1.9em;height:1.9em;color:var(--gold)}
.strip b{display:block;font-size:.82rem;font-weight:600}
.strip small{color:rgba(243,235,221,.8);font-size:.7rem}

/* ---------- history / about ---------- */
.ptitle{margin-bottom:22px}
.ptitle h1{font-size:clamp(1.7rem,3.4vw,2.4rem);font-weight:700}
.ptitle p{color:rgba(243,235,221,.88);font-size:.92rem;margin-top:6px;max-width:680px}
.panel{padding:22px 24px;margin-bottom:20px}
.panel h2{font-size:1.08rem;font-weight:600;color:var(--gold-light);margin-bottom:10px;display:flex;gap:10px;align-items:center}
.panel p,.panel li{font-size:.88rem;line-height:1.75;color:rgba(243,235,221,.92)}
.panel ul,.panel ol{padding-left:22px;margin-top:6px}
.toolbar{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:16px}
.toolbar input,.toolbar select{font-family:var(--font);font-size:.86rem;padding:10px 14px;border-radius:10px;border:1px solid var(--line);background:rgba(250,245,234,.95);color:var(--forest);outline:none}
.toolbar input{flex:1;min-width:200px}
.toolbar input:focus,.toolbar select:focus{box-shadow:0 0 0 3px rgba(197,164,109,.4)}
.toolbar .btn{padding:10px 18px;font-size:.85rem}
.tw{overflow-x:auto;border-radius:12px;border:1px solid var(--line)}
table{width:100%;border-collapse:collapse;font-size:.82rem;min-width:860px}
th{background:rgba(197,164,109,.16);color:var(--gold-light);text-align:left;font-weight:600;padding:11px 14px;white-space:nowrap}
td{padding:11px 14px;border-top:1px solid rgba(197,164,109,.18);color:rgba(243,235,221,.95);vertical-align:middle}
tbody tr{transition:background .2s}
tbody tr:hover{background:rgba(197,164,109,.08)}
.tag{display:inline-block;padding:3px 12px;border-radius:999px;font-size:.74rem;font-weight:600;white-space:nowrap}
.tag.approved{background:rgba(168,184,150,.2);color:var(--sage-light);border:1px solid var(--sage)}
.tag.rejected{background:rgba(192,122,102,.18);color:#E0A491;border:1px solid var(--clay)}
.empty{text-align:center;padding:46px 10px;color:rgba(243,235,221,.8)}
.empty .ic{width:42px;height:42px;color:var(--gold);margin-bottom:10px}
details.all summary{cursor:pointer;color:var(--gold-light);font-size:.78rem}
details.all .pop{margin-top:8px;font-size:.74rem;line-height:1.7;color:rgba(243,235,221,.9);min-width:220px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px;margin-top:10px}
.stat{border:1px solid var(--line);border-radius:12px;padding:12px 14px;background:rgba(36,59,47,.5)}
.stat b{display:block;font-size:1.25rem;color:var(--gold-light)}
.stat span{font-size:.72rem;color:rgba(243,235,221,.8)}
.imp{display:grid;grid-template-columns:minmax(150px,1.2fr) 80px minmax(80px,2fr) 54px;gap:10px;align-items:center;padding:7px 0;border-top:1px solid rgba(197,164,109,.15);font-size:.82rem}
.imp .bar{height:8px}
.imp .t{font-size:.7rem;color:rgba(243,235,221,.7)}
.imp b{text-align:right;color:var(--gold-light)}
.treebox{overflow-x:auto}
.treebox svg{width:100%;min-width:640px;height:auto;display:block}
.kv{width:100%;min-width:0;font-size:.82rem}
.kv td:first-child{color:var(--gold-light);width:42%}
code{font-family:ui-monospace,Menlo,Consolas,monospace;font-size:.8rem;color:var(--gold-light)}
pre.tb{font-size:.7rem;line-height:1.5;white-space:pre-wrap;word-break:break-word;margin-top:8px;padding:10px;border-radius:8px;background:rgba(0,0,0,.35);max-height:220px;overflow:auto;color:#F2D3C8}

.btn{position:relative;overflow:hidden}
.ripple{position:absolute;border-radius:50%;background:rgba(255,255,255,.5);transform:scale(0);animation:rip .65s ease-out;pointer-events:none}
@keyframes rip{to{transform:scale(3.4);opacity:0}}
.btn.pulse:not([disabled]){animation:btnGlow 2.6s ease-in-out infinite}
@keyframes btnGlow{0%,100%{box-shadow:0 8px 22px rgba(197,164,109,.35),0 0 0 1px rgba(255,255,255,.25) inset}50%{box-shadow:0 8px 34px rgba(197,164,109,.75),0 0 0 1px rgba(255,255,255,.25) inset}}
.tilt{transition:transform .25s ease-out,box-shadow .3s,border-color .3s;will-change:transform}
.gauges{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:14px}
.gg{text-align:center}
.gg svg{width:100%;max-width:120px;display:block;margin:0 auto}
.gtrack{fill:none;stroke:rgba(243,235,221,.16);stroke-width:9;stroke-linecap:round}
.gfill{fill:none;stroke:url(#gGoldBar);stroke-width:9;stroke-linecap:round;stroke-dasharray:100;stroke-dashoffset:100;transition:stroke-dashoffset .8s cubic-bezier(.2,.8,.2,1);filter:drop-shadow(0 0 5px rgba(197,164,109,.7))}
.gg text{fill:var(--ivory);font-size:17px;font-weight:700;font-family:var(--font)}
.gg small{font-size:.68rem;color:rgba(243,235,221,.8)}
.glive{text-align:center;font-size:.68rem;color:rgba(243,235,221,.65);margin-top:6px}
.analyzing{text-align:center;padding:10px 0 4px}
.analyzing svg{width:170px;margin:0 auto;display:block}
.analyzing circle{fill:#C5A46D;animation:nodePulse 1s ease-in-out infinite}
.analyzing p{font-size:.84rem;color:var(--gold-light);margin-top:8px}
@keyframes nodePulse{0%,100%{opacity:.35;transform:scale(.85)}50%{opacity:1;transform:scale(1.1)}}
.analyzing circle,.tn{transform-box:fill-box;transform-origin:center}
.tn{animation:nodePulse 2.6s ease-in-out infinite}
details.why li{opacity:0;animation:liIn .45s ease forwards}
@keyframes liIn{from{opacity:0;transform:translateX(-10px)}to{opacity:1;transform:none}}
.rain{position:fixed;inset:0;pointer-events:none;z-index:90;overflow:hidden}
.rain i{position:absolute;top:-40px;width:26px;height:26px;border-radius:50%;display:grid;place-items:center;font-style:normal;font-size:14px;font-weight:700;color:#7C6030;background:radial-gradient(circle at 35% 30%,#F6E7BC,#C5A46D 60%,#8A6A33);box-shadow:0 4px 10px rgba(0,0,0,.4);animation:fall linear forwards}
@keyframes fall{to{transform:translateY(112vh) rotate(540deg)}}
.ptitle{position:relative}
.ptitle .float{display:block}
.pt1{right:150px;top:-8px;width:84px;height:94px}
.pt2{right:20px;top:-2px;width:104px;height:94px;animation-delay:1.3s}
.fcard .fart{right:16px;top:14px;width:72px;height:76px}
.hero .a1,.hero .a2,.hero .a3,.hero .a4,.hero .a5,.hero .a6{translate:calc(var(--mx,0)*var(--dp,14)*1px) calc(var(--my,0)*var(--dp,14)*1px)}
@media (max-width:760px){.pt1,.pt2{display:none}}

/* ---------- responsive ---------- */
@media (max-width:1100px){
  .phero .a2,.phero .a3,.phero .a5{display:none}
  .hero .a2,.hero .a3{display:none}
  .strip{grid-template-columns:repeat(2,1fr);row-gap:14px}
  .strip div:nth-child(2){border:0}
}
@media (max-width:980px){
  .pgrid{grid-template-columns:1fr}
  .fgrid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .fgrid .fld{grid-column:span 1 !important}
  .cards3{grid-template-columns:1fr}
  .topbar .in{flex-wrap:wrap;gap:12px;padding:12px 18px}
  .nav{order:3;width:100%;overflow-x:auto;margin:0;padding-bottom:2px}
  .nav a{white-space:nowrap}
  .powered{margin-left:auto}
  .phero .a1,.phero .a4,.hero .a1,.hero .a4,.hero .a5,.hero .a6{transform:scale(.7)}
  .hero .a5,.hero .a6{display:none}
}
@media (max-width:620px){
  .stage{padding:20px 14px 30px}
  .fgrid{grid-template-columns:1fr}
  .actions{grid-template-columns:1fr}
  .powered{display:none}
  .phero .a1,.phero .a4,.hero .a1,.hero .a4{display:none}
  .verdict{flex-direction:column;text-align:center}
  .how .body{flex-direction:column}
  .strip{grid-template-columns:1fr}
  .strip div{border:0}
  .imp{grid-template-columns:1fr 60px 1fr 46px}
  .card.ivory{padding:20px 16px}
}
@media (prefers-reduced-motion:reduce){*{animation:none !important;transition:none !important}}
</style>
</head>
<body>
{% from "macros.html" import ic, art %}

<!-- ============ SVG sprite: icons + illustrations ============ -->
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <defs>
    <radialGradient id="gCoin" cx="35%" cy="28%" r="85%"><stop offset="0" stop-color="#F6E7BC"/><stop offset=".45" stop-color="#C5A46D"/><stop offset="1" stop-color="#7C6030"/></radialGradient>
    <linearGradient id="gCard" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3A5646"/><stop offset="1" stop-color="#16261D"/></linearGradient>
    <linearGradient id="gGoldBar" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#E4CF9E"/><stop offset="1" stop-color="#A98848"/></linearGradient>
    <linearGradient id="gRoof" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8A9C79"/><stop offset="1" stop-color="#4E6142"/></linearGradient>
    <linearGradient id="gPaper" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FBF5E7"/><stop offset="1" stop-color="#E3D6BB"/></linearGradient>
  </defs>

  <!-- icons (24x24, stroke) -->
  <symbol id="ic-user" viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21v-1a6 6 0 0 1 6-6h4a6 6 0 0 1 6 6v1"/></symbol>
  <symbol id="ic-briefcase" viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2M3 13h18"/></symbol>
  <symbol id="ic-card" viewBox="0 0 24 24"><rect x="2" y="5" width="20" height="14" rx="2"/><path d="M2 10h20M6 15h4"/></symbol>
  <symbol id="ic-rocket" viewBox="0 0 24 24"><path d="M5 15c-1.5 1.3-2 5-2 5s3.7-.5 5-2c.7-.8.7-2.1-.1-2.9-.8-.8-2.1-.8-2.9-.1z"/><path d="M12 15l-3-3a22 22 0 0 1 2-4 12.9 12.9 0 0 1 11-6c0 2.7-.8 7.5-6 11a22 22 0 0 1-4 2z"/><path d="M9 12H4s.6-3 2-4c1.6-1 5 0 5 0M12 15v5s3-.6 4-2c1-1.6 0-5 0-5"/></symbol>
  <symbol id="ic-reset" viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></symbol>
  <symbol id="ic-shield" viewBox="0 0 24 24"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></symbol>
  <symbol id="ic-bolt" viewBox="0 0 24 24"><path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/></symbol>
  <symbol id="ic-lock" viewBox="0 0 24 24"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></symbol>
  <symbol id="ic-info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/></symbol>
  <symbol id="ic-trend" viewBox="0 0 24 24"><path d="M22 7 13.5 15.5 8.5 10.5 2 17"/><path d="M16 7h6v6"/></symbol>
  <symbol id="ic-tree" viewBox="0 0 24 24"><rect x="9" y="2" width="6" height="6" rx="1"/><rect x="2" y="16" width="6" height="6" rx="1"/><rect x="16" y="16" width="6" height="6" rx="1"/><path d="M5 16v-2a1 1 0 0 1 1-1h12a1 1 0 0 1 1 1v2M12 8v5"/></symbol>
  <symbol id="ic-file" viewBox="0 0 24 24"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8M8 17h8"/></symbol>
  <symbol id="ic-target" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></symbol>
  <symbol id="ic-search" viewBox="0 0 24 24"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></symbol>
  <symbol id="ic-trash" viewBox="0 0 24 24"><path d="M3 6h18M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6M10 11v6M14 11v6"/></symbol>
  <symbol id="ic-clock" viewBox="0 0 24 24"><circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/></symbol>
  <symbol id="ic-arrow" viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></symbol>
  <symbol id="ic-layers" viewBox="0 0 24 24"><path d="m12 2 10 5-10 5L2 7z"/><path d="m2 12 10 5 10-5M2 17l10 5 10-5"/></symbol>
  <symbol id="ic-eye" viewBox="0 0 24 24"><path d="M2 12s4-8 10-8 10 8 10 8-4 8-10 8S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></symbol>
  <symbol id="ic-bank" viewBox="0 0 24 24"><path d="M3 22h18M6 18v-7M10 18v-7M14 18v-7M18 18v-7M12 2 3 7h18z"/></symbol>

  <!-- illustrations -->
  <symbol id="a-coin" viewBox="0 0 120 120">
    <ellipse cx="60" cy="68" rx="53" ry="50" fill="#6B5226"/>
    <circle cx="60" cy="58" r="53" fill="url(#gCoin)"/>
    <circle cx="60" cy="58" r="53" fill="none" stroke="#F6E7BC" stroke-opacity=".8" stroke-width="3"/>
    <circle cx="60" cy="58" r="43" fill="none" stroke="#9C7D45" stroke-width="2.5"/>
    <text x="60" y="80" text-anchor="middle" font-size="58" font-weight="700" fill="#FBF1D2" stroke="#9C7D45" stroke-width="1" font-family="Poppins,Arial,sans-serif">&#8377;</text>
    <path d="M22 36a44 44 0 0 1 30-19" stroke="#fff" stroke-opacity=".6" stroke-width="4" fill="none" stroke-linecap="round"/>
  </symbol>
  <symbol id="a-doc" viewBox="0 0 140 170">
    <rect x="18" y="16" width="104" height="140" rx="8" fill="#B9AD93" transform="rotate(4 68 84)"/>
    <rect x="12" y="8" width="104" height="140" rx="8" fill="url(#gPaper)" stroke="#CDBF9F" stroke-width="2"/>
    <rect x="26" y="26" width="40" height="6" rx="3" fill="#D8C9A8"/>
    <rect x="26" y="42" width="76" height="6" rx="3" fill="#D8C9A8"/><rect x="26" y="56" width="70" height="6" rx="3" fill="#D8C9A8"/>
    <rect x="26" y="70" width="76" height="6" rx="3" fill="#D8C9A8"/><rect x="26" y="84" width="56" height="6" rx="3" fill="#D8C9A8"/>
    <rect x="26" y="98" width="68" height="6" rx="3" fill="#D8C9A8"/>
    <circle cx="90" cy="124" r="17" fill="#6F8061" stroke="#A8B896" stroke-width="3"/>
    <path d="m81 124 7 7 12-14" stroke="#F3EBDD" stroke-width="4.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  </symbol>
  <symbol id="a-house" viewBox="0 0 150 140">
    <ellipse cx="75" cy="128" rx="62" ry="9" fill="#000" opacity=".3"/>
    <rect x="94" y="14" width="14" height="30" fill="#8A6E4E"/>
    <rect x="22" y="62" width="106" height="62" fill="#F3EBDD"/>
    <rect x="22" y="62" width="30" height="62" fill="#D9CCB1"/>
    <polygon points="8,66 75,10 142,66 128,66 75,24 22,66" fill="url(#gRoof)"/>
    <polygon points="75,10 142,66 128,66 75,24" fill="#4E6142"/>
    <rect x="62" y="84" width="28" height="40" rx="3" fill="#C5A46D" stroke="#9C7D45" stroke-width="2"/>
    <circle cx="84" cy="105" r="2.4" fill="#7C6030"/>
    <rect x="96" y="78" width="22" height="20" rx="2" fill="#6F8061" stroke="#243B2F" stroke-width="2"/>
    <rect x="31" y="78" width="14" height="20" rx="2" fill="#6F8061" stroke="#243B2F" stroke-width="2"/>
    <rect x="14" y="122" width="122" height="8" rx="4" fill="#6F8061"/>
  </symbol>
  <symbol id="a-card" viewBox="0 0 170 110">
    <rect x="4" y="6" width="160" height="98" rx="12" fill="url(#gCard)" stroke="#6F8061" stroke-width="2"/>
    <rect x="18" y="26" width="28" height="22" rx="4" fill="url(#gGoldBar)"/>
    <path d="M18 37h28M32 26v22" stroke="#7C6030" stroke-width="1.4"/>
    <text x="18" y="72" font-size="11.5" fill="#F3EBDD" font-family="ui-monospace,Menlo,monospace" letter-spacing="1.2">1234 5678 9012 3456</text>
    <circle cx="128" cy="88" r="10" fill="#C5A46D" opacity=".9"/><circle cx="142" cy="88" r="10" fill="#E4CF9E" opacity=".8"/>
    <path d="M110 22c18-6 38 4 46 18" stroke="#fff" stroke-opacity=".12" stroke-width="10" fill="none"/>
  </symbol>
  <symbol id="a-pie" viewBox="0 0 120 120">
    <ellipse cx="60" cy="108" rx="44" ry="7" fill="#000" opacity=".3"/>
    <ellipse cx="60" cy="76" rx="46" ry="30" fill="#7A5F2E"/>
    <ellipse cx="60" cy="66" rx="46" ry="30" fill="#C5A46D"/>
    <path d="M60 66 L60 36 A46 30 0 0 1 106 66 Z" fill="#243B2F" transform="translate(6 -9)"/>
    <path d="M60 66 L106 66 A46 30 0 0 1 60 96 Z" fill="#E4CF9E"/>
    <ellipse cx="60" cy="66" rx="46" ry="30" fill="none" stroke="#F6E7BC" stroke-width="1.5" opacity=".7"/>
  </symbol>
  <symbol id="a-bag" viewBox="0 0 120 130">
    <ellipse cx="60" cy="123" rx="40" ry="6" fill="#000" opacity=".3"/>
    <path d="M40 22 Q60 34 80 22 L74 8 Q60 16 46 8 Z" fill="#C5A46D"/>
    <path d="M44 30 C8 60 4 118 60 118 C116 118 112 60 76 30 Q60 40 44 30Z" fill="url(#gCoin)" stroke="#7C6030" stroke-width="2"/>
    <path d="M46 36 Q60 44 74 36" stroke="#7C6030" stroke-width="4" fill="none" stroke-linecap="round"/>
    <text x="60" y="96" text-anchor="middle" font-size="46" font-weight="700" fill="#FBF1D2" stroke="#9C7D45" stroke-width="1" font-family="Poppins,Arial,sans-serif">&#8377;</text>
  </symbol>
  <symbol id="a-calc" viewBox="0 0 100 130">
    <rect x="8" y="6" width="84" height="118" rx="12" fill="url(#gCard)" stroke="#C5A46D" stroke-width="2.5"/>
    <rect x="18" y="16" width="64" height="26" rx="5" fill="#F3EBDD"/>
    <text x="76" y="35" text-anchor="end" font-size="16" font-family="ui-monospace,Menlo,monospace" font-weight="700" fill="#243B2F">750</text>
    <g fill="#6F8061">
      <rect x="16" y="52" width="14" height="14" rx="3"/><rect x="36" y="52" width="14" height="14" rx="3"/><rect x="56" y="52" width="14" height="14" rx="3"/>
      <rect x="16" y="72" width="14" height="14" rx="3"/><rect x="36" y="72" width="14" height="14" rx="3"/><rect x="56" y="72" width="14" height="14" rx="3"/>
      <rect x="16" y="92" width="14" height="14" rx="3"/><rect x="36" y="92" width="14" height="14" rx="3"/><rect x="56" y="92" width="14" height="14" rx="3"/>
    </g>
    <g fill="url(#gGoldBar)"><rect x="76" y="52" width="10" height="34" rx="3"/><rect x="76" y="92" width="10" height="14" rx="3"/></g>
  </symbol>
  <symbol id="a-bars" viewBox="0 0 140 100">
    <ellipse cx="70" cy="95" rx="60" ry="5" fill="#000" opacity=".3"/>
    <polygon points="6,92 64,92 58,70 12,70" fill="url(#gGoldBar)"/><polygon points="12,70 58,70 62,64 16,64" fill="#F6E7BC"/>
    <polygon points="72,92 130,92 124,70 78,70" fill="url(#gGoldBar)"/><polygon points="78,70 124,70 128,64 82,64" fill="#F6E7BC"/>
    <polygon points="38,66 98,66 92,44 44,44" fill="url(#gGoldBar)"/><polygon points="44,44 92,44 96,38 48,38" fill="#F6E7BC"/>
    <text x="68" y="62" text-anchor="middle" font-size="12" font-weight="700" fill="#7C6030" font-family="Poppins,Arial,sans-serif">999</text>
  </symbol>
  <symbol id="a-chart" viewBox="0 0 130 110">
    <rect x="4" y="4" width="122" height="102" rx="12" fill="url(#gCard)" stroke="#6F8061" stroke-width="2"/>
    <rect x="20" y="66" width="16" height="28" rx="3" fill="#6F8061"/><rect x="44" y="52" width="16" height="42" rx="3" fill="#A8B896"/>
    <rect x="68" y="40" width="16" height="54" rx="3" fill="#C5A46D"/><rect x="92" y="26" width="16" height="68" rx="3" fill="#E4CF9E"/>
    <path d="M20 54 L50 40 L74 28 L104 14" stroke="#F3EBDD" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
    <polyline points="94,12 106,13 105,25" stroke="#F3EBDD" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  </symbol>
  <symbol id="a-shield" viewBox="0 0 100 120">
    <path d="M50 6 L90 20 V58 C90 86 68 104 50 114 C32 104 10 86 10 58 V20 Z" fill="url(#gRoof)" stroke="#C5A46D" stroke-width="4"/>
    <path d="M50 6 L90 20 V58 C90 86 68 104 50 114Z" fill="#000" opacity=".14"/>
    <path d="M30 60 L45 76 L72 42" stroke="#F3EBDD" stroke-width="9" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
  </symbol>
</svg>

<!-- ============ cinematic financial-city background (painted on a canvas) ============ -->
<div class="bg" aria-hidden="true">
  <canvas id="scene"></canvas>
  {% for i in range(26) %}<i class="bk" style="left:{{ (i*37+11)%100 }}%;top:{{ (i*53+7)%100 }}%;--s:{{ 3+(i*7)%12 }}px;--d:{{ (i*13)%9 }}s;--t:{{ 8+(i*5)%9 }}s"></i>{% endfor %}
  <div class="veil"></div>
</div>

<header class="topbar">
  <div class="in">
    <a class="brand" href="{{ url_for('home') }}">
      {{ ic('bank','logo') }}
      <span><b>LOANWISE AI</b><small>Smart Loan Decisions, Better Tomorrow</small></span>
    </a>
    <nav class="nav">
      <a href="{{ url_for('home') }}" class="{{ 'on' if page=='home' }}">Home</a>
      <a href="{{ url_for('predict_page') }}" class="{{ 'on' if page=='predict' }}">Prediction</a>
      <a href="{{ url_for('history') }}" class="{{ 'on' if page=='history' }}">Prediction History</a>
      <a href="{{ url_for('about') }}" class="{{ 'on' if page=='about' }}">About the Model</a>
    </nav>
    <div class="powered">{{ ic('tree') }}<span><small>Powered by</small><b>Decision Tree Classifier</b></span></div>
  </div>
</header>

<main class="stage">
{% block content %}{% endblock %}
</main>

<footer class="foot">&copy; {{ year }} LOANWISE AI. All rights reserved.</footer>

<script>
document.querySelectorAll('a[href^="/"]').forEach(function(a){
  a.addEventListener('click',function(e){
    if(e.metaKey||e.ctrlKey||e.shiftKey||a.target==='_blank')return;
    e.preventDefault();var h=a.href;document.body.classList.add('leaving');
    setTimeout(function(){location.href=h},180);
  });
});
window.addEventListener('pageshow',function(){document.body.classList.remove('leaving')});
(function(){
  var cv=document.getElementById('scene'); if(!cv||!cv.getContext) return;
  var cx=cv.getContext('2d'), seed=11, lastW=0, lastH=0;
  function rnd(){seed=(seed*16807)%2147483647;return (seed-1)/2147483646}
  function quad(a,b,c,d){cx.beginPath();cx.moveTo(a[0],a[1]);cx.lineTo(b[0],b[1]);cx.lineTo(c[0],c[1]);cx.lineTo(d[0],d[1]);cx.closePath()}
  // glass tower facade in mild perspective: top edge ta->tb, bottom edge ba->bb
  function facade(xa,xb,ta,tb,ba,bb,cell,rowh,lit,tone){
    function P(u,v){var x=xa+(xb-xa)*u,t=ta+(tb-ta)*u,b=ba+(bb-ba)*u;return [x,t+(b-t)*v]}
    var g=cx.createLinearGradient(xa,0,xb,0);
    g.addColorStop(0,'rgba(8,34,24,'+tone+')');g.addColorStop(.5,'rgba(19,68,49,'+tone+')');g.addColorStop(1,'rgba(8,30,21,'+tone+')');
    quad(P(0,0),P(1,0),P(1,1),P(0,1));cx.fillStyle=g;cx.fill();
    var cols=Math.max(4,Math.round((xb-xa)/cell)), rows=Math.max(6,Math.round(((ba+bb)/2-(ta+tb)/2)/rowh));
    for(var i=0;i<cols;i++){for(var j=0;j<rows;j++){
      var r=rnd(),col;
      if(r<lit) col='rgba(255,206,112,'+(.45+rnd()*.5)+')';
      else if(r<.58) col='rgba(120,200,160,'+(.16+rnd()*.14)+')';
      else if(r<.82) col='rgba(70,140,108,.16)';
      else continue;
      var u0=(i+.12)/cols,u1=(i+.80)/cols,v0=(j+.15)/rows,v1=(j+.72)/rows;
      quad(P(u0,v0),P(u1,v0),P(u1,v1),P(u0,v1));cx.fillStyle=col;cx.fill();
    }}
    var s=cx.createLinearGradient(xa,0,xb,0);
    s.addColorStop(0,'rgba(180,255,220,.12)');s.addColorStop(.4,'rgba(180,255,220,0)');s.addColorStop(1,'rgba(0,0,0,.28)');
    quad(P(0,0),P(1,0),P(1,1),P(0,1));cx.fillStyle=s;cx.fill();
  }
  function dot(x,y,r,blur){cx.beginPath();cx.fillStyle='rgba(255,214,120,.92)';cx.shadowColor='rgba(255,200,90,.95)';cx.shadowBlur=blur;cx.arc(x,y,r,0,7);cx.fill();cx.shadowBlur=0}
  function draw(){
    var dpr=Math.min(window.devicePixelRatio||1,2),W=window.innerWidth,H=window.innerHeight;
    lastW=W;lastH=H;seed=11;
    cv.width=Math.round(W*dpr);cv.height=Math.round(H*dpr);cx.setTransform(dpr,0,0,dpr,0,0);
    var g=cx.createLinearGradient(0,0,0,H);g.addColorStop(0,'#0a281e');g.addColorStop(.55,'#11392B');g.addColorStop(1,'#06160F');
    cx.fillStyle=g;cx.fillRect(0,0,W,H);
    var rg=cx.createRadialGradient(W*.5,H*.3,0,W*.5,H*.3,W*.55);rg.addColorStop(0,'rgba(70,150,110,.28)');rg.addColorStop(1,'rgba(70,150,110,0)');
    cx.fillStyle=rg;cx.fillRect(0,0,W,H);
    // distant, hazy towers
    [[.20,.27,.34],[.27,.36,.22],[.36,.44,.40],[.44,.53,.30],[.53,.62,.38],[.62,.71,.26],[.71,.80,.36]].forEach(function(t){
      facade(W*t[0],W*t[1],H*t[2],H*(t[2]+.02),H,H,9,11,.10,.55)});
    var hz=cx.createLinearGradient(0,H*.2,0,H);hz.addColorStop(0,'rgba(20,70,52,0)');hz.addColorStop(1,'rgba(20,70,52,.55)');
    cx.fillStyle=hz;cx.fillRect(0,0,W,H);
    // near glass towers (left + right)
    facade(W*.15,W*.32,H*.10,H*.14,H*.96,H,10,12,.17,.95);
    facade(-W*.03,W*.19,-H*.06,H*.02,H,H,11,13,.20,1);
    facade(W*.68,W*.85,H*.12,H*.08,H,H*.96,10,12,.17,.95);
    facade(W*.81,W*1.03,H*.02,-H*.06,H,H,11,13,.20,1);
    // dark trees
    function trees(x0,x1,n){for(var k=0;k<n;k++){var x=x0+(x1-x0)*rnd(),y=H*(.80+rnd()*.2),r=H*(.04+rnd()*.07);
      var tg=cx.createRadialGradient(x,y,0,x,y,r);tg.addColorStop(0,'rgba(3,14,9,.95)');tg.addColorStop(1,'rgba(3,14,9,0)');
      cx.fillStyle=tg;cx.beginPath();cx.arc(x,y,r,0,7);cx.fill()}}
    trees(-W*.05,W*.34,48);trees(W*.66,W*1.05,48);trees(W*.3,W*.7,16);
    var gg=cx.createLinearGradient(0,H*.86,0,H);gg.addColorStop(0,'rgba(3,14,9,0)');gg.addColorStop(1,'rgba(3,14,9,.85)');
    cx.fillStyle=gg;cx.fillRect(0,H*.86,W,H*.14);
    // dotted golden string-lights
    function arc(x0,y0,qx,qy,x1,y1){for(var t=0;t<=1;t+=.035){var u=1-t;dot(u*u*x0+2*u*t*qx+t*t*x1,u*u*y0+2*u*t*qy+t*t*y1,1.7,10)}}
    arc(W*.02,H*.30,W*.10,H*.14,W*.20,H*.38);arc(W*.04,H*.54,W*.12,H*.42,W*.25,H*.60);
    arc(W*.98,H*.30,W*.90,H*.14,W*.80,H*.38);arc(W*.96,H*.54,W*.88,H*.42,W*.75,H*.60);
    // soft gold bokeh + bright dots in the trees
    for(var i=0;i<46;i++){var x=rnd()*W,y=H*(.45+rnd()*.55),r=4+rnd()*18;
      var bg=cx.createRadialGradient(x,y,0,x,y,r);bg.addColorStop(0,'rgba(255,214,120,'+(.22+rnd()*.4)+')');bg.addColorStop(1,'rgba(255,214,120,0)');
      cx.fillStyle=bg;cx.beginPath();cx.arc(x,y,r,0,7);cx.fill()}
    for(i=0;i<80;i++){var left=rnd()<.5;dot(left?W*rnd()*.3:W*(.7+rnd()*.3),H*(.58+rnd()*.4),1.3+rnd()*2.4,12)}
    var vg=cx.createRadialGradient(W/2,H*.45,Math.min(W,H)*.35,W/2,H*.5,Math.max(W,H)*.75);
    vg.addColorStop(0,'rgba(2,10,6,0)');vg.addColorStop(1,'rgba(2,10,6,.72)');cx.fillStyle=vg;cx.fillRect(0,0,W,H);
  }
  draw();var rt;
  window.addEventListener('resize',function(){clearTimeout(rt);rt=setTimeout(function(){
    if(window.innerWidth!==lastW||Math.abs(window.innerHeight-lastH)>120) draw()},150)});
})();

// mouse parallax for floating illustrations
(function(){
  var b=document.body;
  window.addEventListener('mousemove',function(e){
    b.style.setProperty('--mx',((e.clientX/window.innerWidth)-.5)*2);
    b.style.setProperty('--my',((e.clientY/window.innerHeight)-.5)*2);
  },{passive:true});
})();

// 3D tilt on cards
document.querySelectorAll('.tilt').forEach(function(el){
  el.addEventListener('mousemove',function(e){
    var r=el.getBoundingClientRect(),x=(e.clientX-r.left)/r.width-.5,y=(e.clientY-r.top)/r.height-.5;
    el.style.transform='perspective(700px) rotateX('+(-y*7)+'deg) rotateY('+(x*9)+'deg) translateY(-4px)';
  });
  el.addEventListener('mouseleave',function(){el.style.transform=''});
});

// button ripple
document.addEventListener('click',function(e){
  var b=e.target.closest&&e.target.closest('.btn'); if(!b) return;
  var r=b.getBoundingClientRect(),s=Math.max(r.width,r.height),sp=document.createElement('span');
  sp.className='ripple';sp.style.width=sp.style.height=s+'px';
  sp.style.left=(e.clientX-r.left-s/2)+'px';sp.style.top=(e.clientY-r.top-s/2)+'px';
  b.appendChild(sp);setTimeout(function(){sp.remove()},650);
});

// count-up numbers
(function(){
  var els=document.querySelectorAll('[data-count]'); if(!els.length) return;
  els.forEach(function(el){
    var to=parseFloat(el.getAttribute('data-count')),t0=performance.now(),dur=1100;
    function f(t){var k=Math.min(1,(t-t0)/dur),v=to*(1-Math.pow(1-k,3));el.textContent=Math.round(v).toLocaleString();if(k<1)requestAnimationFrame(f)}
    requestAnimationFrame(f);
  });
})();

</script>
{% block scripts %}{% endblock %}
</body>
</html>
"""

T["home.html"] = r"""{% extends "base.html" %}
{% from "macros.html" import ic, art %}
{% block content %}
<section class="hero">
  {{ art('coin','a1') }}{{ art('doc','a2') }}{{ art('pie','a3') }}{{ art('house','a4') }}{{ art('coin','a5') }}{{ art('card','a6') }}
  <span class="pill">AI POWERED</span>
  <h1 class="big">Smart Loan Decisions,<br><span class="gold">Better Tomorrow.</span></h1>
  <p class="sub">LOANWISE AI estimates whether a loan application is likely to be approved. Enter the applicant's details and a trained Decision Tree machine learning model returns a prediction in a moment.</p>
  <div class="chip">{{ ic('tree') }}<span>Powered by a <b class="gold">Decision Tree</b> Classifier trained on {{ n_features }} applicant &amp; loan features</span></div><br>
  <a class="btn gold" href="{{ url_for('predict_page') }}">Get Started {{ ic('arrow') }}</a>
</section>

<section class="cards3">
  <article class="glass fcard tilt">{{ art('calc','fart',10) }}<div class="badge">{{ ic('bolt') }}</div><h3>Instant Predictions</h3>
    <p>Fill in one form and receive a loan-status prediction straight from the model, with no waiting and no sign-up.</p></article>
  <article class="glass fcard tilt">{{ art('chart','fart',10) }}<div class="badge">{{ ic('layers') }}</div><h3>Data-Driven Decisions</h3>
    <p>Predictions come from patterns a Decision Tree learned from historical loan data: income, credit score, loan size, interest rate and more.</p></article>
  <article class="glass fcard tilt">{{ art('shield','fart',10) }}<div class="badge">{{ ic('eye') }}</div><h3>Model Transparency</h3>
    <p>See which splits your application went through and which features matter most to the model on the About page.</p></article>
</section>
{% endblock %}
"""

T["predict.html"] = r"""{% extends "base.html" %}
{% from "macros.html" import ic, art %}
{% block title %}Loan Approval Prediction \u2013 LOANWISE AI{% endblock %}
{% block content %}
<section class="phero">
  {{ art('coin','a1',18) }}{{ art('doc','a2',26) }}{{ art('pie','a3',22) }}{{ art('house','a4',16) }}{{ art('coin','a5',24) }}
  <span class="pill">AI POWERED</span>
  <h1 class="big">Loan Approval Prediction</h1>
  <p class="sub">Get instant prediction on your loan eligibility using<br><b class="gold">Decision Tree</b> Machine Learning Model</p>
  <ul class="trust">
    <li>{{ ic('shield') }} Transparent Prediction</li>
    <li>{{ ic('bolt') }} Instant Results</li>
    <li>{{ ic('lock') }} Secure &amp; Private</li>
  </ul>
</section>

<div class="pgrid">
  <form id="loanForm" class="card ivory" novalidate autocomplete="off">
    <div id="formErr" class="formerr" role="alert"></div>
    {% for s in sections %}
    <div class="sec">
      <h2>{{ ic(s.icon) }} {{ s.title }}</h2>
      <div class="fgrid">
        {% for f in s.fields %}
        <div class="fld" data-name="{{ f.name }}" style="grid-column:span {{ f.span }}">
          <label for="f_{{ f.name }}">{{ f.label }}</label>
          {% if f.kind == 'cat' %}
          <select id="f_{{ f.name }}" name="{{ f.name }}" required>
            {% for o in f.options %}<option value="{{ o }}" {{ 'selected' if o == f.default }}>{{ o }}</option>{% endfor %}
          </select>
          {% else %}
          <input id="f_{{ f.name }}" name="{{ f.name }}" type="number" inputmode="decimal" required
                 min="{{ f.min }}" max="{{ f.max }}" step="{{ f.step if f.step else 1 }}" value="{{ f.default }}">
          {% endif %}
          <div class="err"></div>
        </div>
        {% endfor %}
      </div>
    </div>
    {% endfor %}
    <div class="actions">
      <button type="reset" class="btn line" id="resetBtn">{{ ic('reset') }} Reset</button>
      <button type="submit" class="btn gold pulse" id="predictBtn">{{ ic('rocket') }} <span>Predict Loan Status</span></button>
    </div>
    <div class="safe">{{ ic('shield') }} Entries are saved only to this app's prediction history and are never shared.</div>
  </form>

  <aside>
    <section class="glass result" aria-live="polite">
      <h2>{{ ic('trend') }} Prediction Result</h2>
      {% if not diag.loaded %}
      <div class="alert"><b>The model could not be loaded.</b><br>{{ diag.error }}
        {% if diag.hint %}<br><br><b>How to fix:</b> {{ diag.hint }}{% endif %}
        <br><br>Full details: <a href="{{ url_for('health') }}"><code>/health</code></a> and the server logs.</div>
      {% else %}
      <div id="resultBody">
        <div class="verdict idle">
          <div class="ring">{{ ic('target') }}</div>
          <div><h3>Awaiting prediction</h3><p>Complete the form and press <b>Predict Loan Status</b>. The model's answer appears here.</p></div>
        </div>
        <div class="gauges">
          <div class="gg"><svg viewBox="0 0 120 74"><path class="gtrack" d="M10 64A50 50 0 0 1 110 64"/><path id="gScore" class="gfill" d="M10 64A50 50 0 0 1 110 64" pathLength="100"/><text id="gScoreT" x="60" y="58" text-anchor="middle">&ndash;</text></svg><small>Credit score</small></div>
          <div class="gg"><svg viewBox="0 0 120 74"><path class="gtrack" d="M10 64A50 50 0 0 1 110 64"/><path id="gRate" class="gfill" d="M10 64A50 50 0 0 1 110 64" pathLength="100"/><text id="gRateT" x="60" y="58" text-anchor="middle">&ndash;</text></svg><small>Interest rate</small></div>
          <div class="gg"><svg viewBox="0 0 120 74"><path class="gtrack" d="M10 64A50 50 0 0 1 110 64"/><path id="gLti" class="gfill" d="M10 64A50 50 0 0 1 110 64" pathLength="100"/><text id="gLtiT" x="60" y="58" text-anchor="middle">&ndash;</text></svg><small>Loan % of income</small></div>
        </div>
        <p class="glive">Live preview of your entries &ndash; this is not a prediction.</p>
      </div>
      <div class="note" style="margin-top:12px">{{ ic('info') }}<span>This prediction is an estimate based on the information provided and is not a guaranteed lending decision.</span></div>
      {% endif %}
    </section>

    <section class="glass how tilt">
      <h2>{{ ic('tree') }} How It Works</h2>
      <div class="body">
        <p>Our Decision Tree model analyzes {{ n_features }} key factors, including income, credit score, loan amount and credit history, to predict loan approval.</p>
        <svg class="tree" viewBox="0 0 160 120" aria-hidden="true">
          <g stroke="#C5A46D" stroke-width="1.6" fill="none"><path d="M80 22V38M80 38H42M80 38H118M42 38V54M118 38V54M42 66 24 84M42 66 60 84M118 66 100 84M118 66 136 84"/></g>
          <circle class="tn" cx="80" cy="14" r="10" fill="#C5A46D"/><circle class="tn" style="animation-delay:.3s" cx="42" cy="60" r="10" fill="#C5A46D"/><circle class="tn" style="animation-delay:.6s" cx="118" cy="60" r="10" fill="#C5A46D"/>
          <circle class="tn" style="animation-delay:.9s" cx="24" cy="94" r="9" fill="#6F8061"/><circle class="tn" style="animation-delay:1.2s" cx="60" cy="94" r="9" fill="#6F8061"/><circle class="tn" style="animation-delay:1.5s" cx="100" cy="94" r="9" fill="#C5A46D"/><circle class="tn" style="animation-delay:1.8s" cx="136" cy="94" r="9" fill="#C5A46D"/>
        </svg>
      </div>
    </section>
  </aside>
</div>

<section class="glass strip">
  <div>{{ ic('file') }}<span><b data-count="{{ n_features }}">{{ n_features }}</b><small>Input Features</small></span></div>
  <div>{{ ic('tree') }}<span><b>Decision Tree</b><small>ML Algorithm</small></span></div>
  <div>{{ ic('eye') }}<span><b>Transparent Logic</b><small>See the splits used</small></span></div>
  <div>{{ ic('shield') }}<span><b>Privacy First</b><small>Never shared</small></span></div>
</section>
{% endblock %}

{% block scripts %}
<script>
(function(){
  var form=document.getElementById('loanForm'); if(!form) return;
  var btn=document.getElementById('predictBtn'), formErr=document.getElementById('formErr');
  var body=document.getElementById('resultBody');
  var income=form.elements['person_income'], loan=form.elements['loan_amnt'], pct=form.elements['loan_percent_income'];
  var pctTouched=false, IDLE=body?body.innerHTML:'';
  var ANALYZING='<div class="analyzing"><svg viewBox="0 0 160 110"><g stroke="#C5A46D" stroke-width="1.6" fill="none"><path d="M80 20V34M80 34H40M80 34H120M40 34V48M120 34V48M40 62 22 78M40 62 58 78M120 62 102 78M120 62 138 78"/></g>'+
    '<circle cx="80" cy="12" r="9"/><circle style="animation-delay:.15s" cx="40" cy="55" r="9"/><circle style="animation-delay:.3s" cx="120" cy="55" r="9"/><circle style="animation-delay:.45s" cx="22" cy="90" r="8"/><circle style="animation-delay:.6s" cx="58" cy="90" r="8"/><circle style="animation-delay:.75s" cx="102" cy="90" r="8"/><circle style="animation-delay:.9s" cx="138" cy="90" r="8"/></svg><p>Walking your application down the tree&hellip;</p></div>';

  function esc(s){return String(s).replace(/[&<>"']/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]})}
  function clearErrors(){formErr.classList.remove('show');form.querySelectorAll('.fld').forEach(function(f){f.classList.remove('bad');f.querySelector('.err').textContent=''})}
  function setErr(name,msg){var f=form.querySelector('.fld[data-name="'+name+'"]');if(f){f.classList.add('bad');f.querySelector('.err').textContent=msg}}

  // live gauges (preview of the typed values only)
  function gauge(id,p,text){var el=document.getElementById(id);if(el)el.style.strokeDashoffset=100-Math.max(0,Math.min(1,p))*100;var t=document.getElementById(id+'T');if(t)t.textContent=text}
  function val(n){return parseFloat(form.elements[n].value)}
  function updateGauges(){
    var s=val('credit_score'),r=val('loan_int_rate'),p=val('loan_percent_income');
    gauge('gScore',isNaN(s)?0:(s-300)/600,isNaN(s)?'\u2013':String(s));
    gauge('gRate',isNaN(r)?0:r/30,isNaN(r)?'\u2013':r+'%');
    gauge('gLti',isNaN(p)?0:p/60,isNaN(p)?'\u2013':p+'%');
  }
  ['credit_score','loan_int_rate','loan_percent_income','person_income','loan_amnt'].forEach(function(n){
    form.elements[n].addEventListener('input',function(){setTimeout(updateGauges,0)});
  });
  setTimeout(updateGauges,350);

  function autoPct(){
    if(pctTouched) return;
    var i=parseFloat(income.value), l=parseFloat(loan.value);
    if(i>0 && l>0){ var v=Math.round(l/i*1000)/10; if(v<=100) pct.value=v; }
  }
  pct.addEventListener('input',function(){pctTouched=true});
  income.addEventListener('input',autoPct); loan.addEventListener('input',autoPct);

  function toIdle(){ if(body){body.innerHTML=IDLE; setTimeout(updateGauges,60)} }
  form.addEventListener('reset',function(){pctTouched=false; clearErrors(); toIdle()});

  function countUp(el,to,ms){var t0=performance.now();(function f(t){var k=Math.min(1,(t-t0)/ms);el.textContent=(to*(1-Math.pow(1-k,3))).toFixed(2)+'%';if(k<1)requestAnimationFrame(f)})(t0)}
  function rain(){
    var w=document.createElement('div');w.className='rain';
    for(var i=0;i<28;i++){var c=document.createElement('i');c.style.left=(Math.random()*100)+'%';c.style.animationDelay=(Math.random()*.9)+'s';c.style.animationDuration=(1.8+Math.random()*1.5)+'s';c.textContent='\u20b9';w.appendChild(c)}
    document.body.appendChild(w);setTimeout(function(){w.remove()},3800);
  }

  function showResult(d){
    var ok=d.approved;
    var tick=ok?'<path d="M6 13l4 4 8-9"/>':'<path d="M7 7l10 10M17 7L7 17"/>';
    var h='<div class="verdict pop-in '+(ok?'':'no')+'"><div class="ring"><svg viewBox="0 0 24 24">'+tick+'</svg></div>'+
          '<div><h3>'+esc(d.label)+'</h3><p>'+esc(d.message)+'</p></div></div>';
    if(d.probability!==null && d.probability!==undefined){
      h+='<div class="conf"><div class="row"><span class="l">Model Confidence <svg class="ic" style="width:1em;height:1em" title="Share of training rows in the final tree leaf that match this prediction. Not accuracy."><use href="#ic-info"/></svg></span><b id="confVal">0.00%</b></div>'+
         '<div class="bar"><i id="barFill"></i></div>'+
         '<small>Leaf probability from predict_proba().'+(d.probability_pure?' This tree is fully grown, so its leaves are pure and this value is almost always 100% &ndash; it is <b>not</b> the model&rsquo;s accuracy.':' It is not the model&rsquo;s accuracy.')+'</small></div>';
    }
    if(d.path && d.path.length){
      h+='<details class="why" open><summary><svg class="ic"><use href="#ic-tree"/></svg> Why this result? ('+d.path_total+' decisions in the tree)</summary><ol>'+
         d.path.map(function(s,i){return '<li style="animation-delay:'+(0.5+i*0.09)+'s">'+esc(s)+'</li>'}).join('')+
         (d.path_total>d.path.length?'<li style="animation-delay:'+(0.5+d.path.length*0.09)+'s">&hellip; and '+(d.path_total-d.path.length)+' more</li>':'')+'</ol></details>';
    }
    h+='<button type="button" class="btn ghost again" id="againBtn" style="margin-top:12px;padding:9px 16px;font-size:.8rem">'+'<svg class="ic"><use href="#ic-reset"/></svg> Try another application</button>';
    body.innerHTML=h;
    var bar=document.getElementById('barFill'),cv=document.getElementById('confVal');
    if(bar){requestAnimationFrame(function(){requestAnimationFrame(function(){bar.style.width=(d.probability*100)+'%'})}); countUp(cv,d.probability*100,1100)}
    document.getElementById('againBtn').addEventListener('click',function(){toIdle();document.getElementById('f_person_age').focus()});
    if(ok) rain();
  }

  form.addEventListener('submit',function(e){
    e.preventDefault(); clearErrors();
    if(!form.checkValidity()){
      form.querySelectorAll(':invalid').forEach(function(el){
        var f=el.closest('.fld'); if(f){f.classList.add('bad'); f.querySelector('.err').textContent=el.validationMessage||'Please check this value.'}
      });
      formErr.textContent='Please fix the highlighted fields.'; formErr.classList.add('show'); return;
    }
    var label=btn.querySelector('span'), old=label.textContent;
    btn.disabled=true; label.textContent='Predicting\u2026'; body.innerHTML=ANALYZING;
    var data={}; new FormData(form).forEach(function(v,k){data[k]=v});
    var call=fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)})
      .then(function(r){return r.json().then(function(j){return {ok:r.ok,status:r.status,j:j}})});
    var wait=new Promise(function(r){setTimeout(r,750)});
    Promise.all([call,wait])
      .then(function(a){
        var res=a[0];
        if(res.ok){showResult(res.j)}
        else {
          toIdle();
          if(res.status===400 && res.j.errors){
            Object.keys(res.j.errors).forEach(function(k){setErr(k,res.j.errors[k])});
            formErr.textContent=res.j.error;
          } else {
            formErr.textContent=(res.j.error||'Something went wrong.')+(res.j.diagnostics?' ('+res.j.diagnostics+')':'');
          }
          formErr.classList.add('show');
        }
      })
      .catch(function(){toIdle();formErr.textContent='Could not reach the server. Please try again.';formErr.classList.add('show')})
      .then(function(){btn.disabled=false;label.textContent=old});
  });
})();
</script>
{% endblock %}
"""

T["history.html"] = r"""{% extends "base.html" %}
{% from "macros.html" import ic, art %}
{% block title %}Prediction History \u2013 LOANWISE AI{% endblock %}
{% block content %}
<div class="ptitle">{{ art('bag','pt1',16) }}{{ art('chart','pt2',22) }}<h1>Prediction <span class="gold">History</span></h1>
  <p>Every prediction made with this app is stored in a SQLite database, so it is still here after a restart.</p></div>

<section class="glass panel">
  <form class="toolbar" method="get" action="{{ url_for('history') }}">
    <input type="search" name="q" value="{{ q }}" placeholder="Search by intent, education, home ownership, status, amount, date&hellip;">
    <select name="status" onchange="this.form.submit()">
      <option value="all" {{ 'selected' if status=='all' }}>All statuses</option>
      <option value="approved" {{ 'selected' if status=='approved' }}>Approved</option>
      <option value="rejected" {{ 'selected' if status=='rejected' }}>Not approved</option>
    </select>
    <button class="btn gold" type="submit">{{ ic('search') }} Search</button>
    {% if q or status!='all' %}<a class="btn ghost" href="{{ url_for('history') }}">Clear filters</a>{% endif %}
  </form>
  <form method="post" action="{{ url_for('history_clear') }}" onsubmit="return confirm('Delete ALL saved predictions? This cannot be undone.')" style="margin-bottom:14px;display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
    <span style="font-size:.82rem;color:rgba(243,235,221,.85)">Showing {{ rows|length }} of {{ total }} saved prediction{{ '' if total==1 else 's' }}{% if total>500 %} (latest 500 max){% endif %}</span>
    <button class="btn ghost" type="submit" {{ 'disabled' if total==0 }}>{{ ic('trash') }} Clear history</button>
  </form>

  {% if rows %}
  <div class="tw"><table>
    <thead><tr><th>#</th><th>Date &amp; time</th><th>Age</th><th>Annual income</th><th>Loan amount</th><th>Loan intent</th><th>Credit score</th><th>Prior defaults</th><th>Status</th><th>Confidence</th><th>All inputs</th></tr></thead>
    <tbody>
    {% for r in rows %}
      <tr>
        <td>{{ r.id }}</td>
        <td><time class="lt" datetime="{{ r.created_at }}">{{ r.created_at.replace('T',' ').replace('Z',' UTC') }}</time></td>
        <td>{{ r.inputs.person_age }}</td>
        <td>{{ currency }}{{ '{:,.0f}'.format(r.inputs.person_income) }}</td>
        <td>{{ currency }}{{ '{:,.0f}'.format(r.inputs.loan_amnt) }}</td>
        <td>{{ r.inputs.loan_intent }}</td>
        <td>{{ r.inputs.credit_score }}</td>
        <td>{{ r.inputs.previous_loan_defaults_on_file }}</td>
        <td><span class="tag {{ r.status }}">{{ 'Loan Approved' if r.status=='approved' else 'Not Approved' }}</span></td>
        <td>{{ '%.2f'|format(r.probability*100) ~ '%' if r.probability is not none else '\u2013' }}</td>
        <td><details class="all"><summary>View</summary><div class="pop">{% for k,v in r.details %}{{ k }}: <b>{{ v }}</b><br>{% endfor %}</div></details></td>
      </tr>
    {% endfor %}
    </tbody></table></div>
  {% else %}
  <div class="empty">{{ ic('clock') }}<br>
    {% if total==0 %}No predictions yet. <a class="gold" href="{{ url_for('predict_page') }}"><u>Make your first prediction</u></a>.{% else %}No saved predictions match your search.{% endif %}</div>
  {% endif %}
</section>
{% endblock %}
{% block scripts %}
<script>
document.querySelectorAll('time.lt').forEach(function(t){
  var d=new Date(t.getAttribute('datetime')); if(!isNaN(d)) t.textContent=d.toLocaleString([], {year:'numeric',month:'short',day:'2-digit',hour:'2-digit',minute:'2-digit'});
});
</script>
{% endblock %}
"""

T["about.html"] = r"""{% extends "base.html" %}
{% from "macros.html" import ic, art %}
{% block title %}About the Model \u2013 LOANWISE AI{% endblock %}
{% block content %}
<div class="ptitle">{{ art('calc','pt1',16) }}{{ art('bars','pt2',22) }}<h1>About the <span class="gold">Model</span></h1>
  <p>How LOANWISE AI reaches a prediction, what the model looks at, and where its limits are.</p></div>

<section class="glass panel"><h2>{{ ic('tree') }} What is Decision Tree Classification?</h2>
  <p>A Decision Tree is a flowchart learned from past examples. Each internal node asks a yes/no question about one feature (for example &ldquo;is the interest rate at most 12.8%?&rdquo;), each branch is an answer, and each leaf holds a final class. Here the classes are <b>Loan Approved</b> and <b>Loan Not Approved</b>. The tree chooses its questions automatically, picking the splits that separate approved from not-approved applications best (this model uses the <code>{{ info.criterion if info else 'gini' }}</code> criterion).</p></section>

<section class="glass panel"><h2>{{ ic('layers') }} How a prediction is made</h2>
  <ol>
    <li>You fill in the {{ n_features }} fields on the Prediction page. Every value is validated.</li>
    <li>Categories (gender, education, home ownership, loan intent, previous defaults) are converted to the numeric codes listed below; &ldquo;Loan Percent Income&rdquo; is converted from % to a fraction.</li>
    <li>The values are placed in the exact column order the model was trained with and passed to <code>predict()</code>.</li>
    <li>The application travels from the root question down to one leaf. The class stored in that leaf is the prediction.</li>
  </ol></section>

{% if info %}
<section class="glass panel"><h2>{{ ic('tree') }} The first levels of the actual model</h2>
  <p>Drawn from your trained tree (root and first two levels). &ldquo;Yes&rdquo; follows the left branch.</p>
  <div class="treebox"><svg viewBox="0 0 {{ tree.w }} {{ tree.h }}" role="img" aria-label="Top levels of the decision tree">
    {% for e in tree.edges %}
      <path d="M{{ e.x1 }} {{ e.y1 }} C{{ e.x1 }} {{ (e.y1+e.y2)/2 }}, {{ e.x2 }} {{ (e.y1+e.y2)/2 }}, {{ e.x2 }} {{ e.y2 }}" fill="none" stroke="#C5A46D" stroke-width="1.8" opacity=".8"/>
      <text x="{{ e.lx + (14 if e.label=='No' else -14) }}" y="{{ e.ly }}" text-anchor="middle" font-size="11" fill="#E4CF9E" font-family="Poppins,Arial,sans-serif" font-weight="600">{{ e.label }}</text>
    {% endfor %}
    {% for n in tree.nodes %}
      {% set fill = '#243B2F' if n.kind=='split' else ('#6F8061' if n.good else ('#8A4F3F' if n.kind=='leaf' else '#1B2F23')) %}
      <rect x="{{ n.x-92 }}" y="{{ n.y-24 }}" width="184" height="48" rx="12" fill="{{ fill }}" stroke="#C5A46D" stroke-width="1.6"/>
      {% for ln in n.lines %}
      <text x="{{ n.x }}" y="{{ n.y + (4 if n.lines|length==1 else (-2 + loop.index0*13 - (6 if n.lines|length==3 else 0) )) }}" text-anchor="middle" font-size="11.5" fill="#F3EBDD" font-family="Poppins,Arial,sans-serif">{{ ln }}</text>
      {% endfor %}
    {% endfor %}
  </svg></div></section>

<section class="glass panel"><h2>{{ ic('file') }} Model facts (read from the loaded model)</h2>
  <div class="stats">
    <div class="stat tilt"><b>{{ info.n_features }}</b><span>input features</span></div>
    <div class="stat tilt"><b>{{ '{:,}'.format(info.n_train) }}</b><span>training rows (root node)</span></div>
    <div class="stat tilt"><b>{{ info.depth }}</b><span>tree depth</span></div>
    <div class="stat tilt"><b>{{ '{:,}'.format(info.leaves) }}</b><span>leaves</span></div>
    <div class="stat tilt"><b>{{ '{:,}'.format(info.nodes) }}</b><span>nodes</span></div>
  </div>
  <p style="margin-top:12px"><b>Model evaluation metrics:</b> none are shown, because accuracy, precision, recall and similar scores are not stored in the pickle. They can only be computed on a held-out test set, which was not supplied, so no number has been invented.</p>
</section>

<section class="glass panel"><h2>{{ ic('trend') }} Features used &amp; how much the tree relies on them</h2>
  {% for f in info.importances %}
  <div class="imp"><span>{{ f.label }}</span><span class="t">{{ 'category' if f.kind=='cat' else 'number' }}</span>
    <div class="bar"><i style="width:{{ f.pct }}%"></i></div><b>{{ f.pct }}%</b></div>
  {% endfor %}
  <p style="margin-top:10px;font-size:.78rem;color:rgba(243,235,221,.75)">Importance = share of the tree's total impurity reduction attributed to each feature (<code>feature_importances_</code>).</p>
</section>

<section class="glass panel"><h2>{{ ic('layers') }} Category codes sent to the model</h2>
  <p>The pickle contains only the tree, so these codes are the scikit-learn LabelEncoder (alphabetical) codes of the original dataset values. If your training notebook used a different mapping, edit <code>ENCODINGS</code> at the top of <code>app.py</code>.</p>
  <div class="tw" style="margin-top:10px"><table class="kv"><tbody>
    {% for name, m in encodings.items() %}
    <tr><td>{{ spec[name].label }}</td><td>{% for k,v in m.items()|sort(attribute='1') %}<code>{{ v }}</code> = {{ k }}{{ ' &nbsp;&middot;&nbsp; '|safe if not loop.last }}{% endfor %}</td></tr>
    {% endfor %}
  </tbody></table></div>
  <p style="margin-top:10px;font-size:.8rem">Amount fields have no unit conversion: enter values in the same currency/units as the training data.</p>
</section>
{% else %}
<section class="glass panel"><h2>{{ ic('info') }} Model not loaded</h2>
  <div class="alert">{{ diag.error }}{% if diag.hint %}<br><br><b>How to fix:</b> {{ diag.hint }}{% endif %}</div></section>
{% endif %}

<section class="glass panel"><h2>{{ ic('shield') }} Model loading diagnostics</h2>
  <div class="tw"><table class="kv"><tbody>
    <tr><td>Status</td><td>{{ 'Loaded successfully' if diag.loaded else 'FAILED' }}</td></tr>
    <tr><td>Model file</td><td><code>{{ diag.model_file }}</code></td></tr>
    <tr><td>scikit-learn (inside pickle)</td><td>{{ diag.pickle_sklearn_version or 'unknown' }}</td></tr>
    <tr><td>scikit-learn (this server)</td><td>{{ diag.runtime_sklearn_version or 'not importable' }}</td></tr>
    <tr><td>NumPy / pandas / Python</td><td>{{ diag.numpy_version }} / {{ diag.pandas_version }} / {{ diag.python_version }}</td></tr>
    {% if diag.hint and diag.loaded %}<tr><td>Version note</td><td>{{ diag.hint }}</td></tr>{% endif %}
    {% for w in diag.warnings %}<tr><td>Warning</td><td>{{ w }}</td></tr>{% endfor %}
  </tbody></table></div>
  {% if diag.traceback %}<pre class="tb">{{ diag.traceback }}</pre>{% endif %}
</section>

<section class="glass panel"><h2>{{ ic('info') }} Limitations</h2>
  <ul>
    <li>A prediction is a statistical estimate learned from past data. It is not a lending decision and does not replace a lender's assessment.</li>
    <li>The model only knows the {{ n_features }} features it was trained on; income stability, collateral, employer, documents and many other factors are invisible to it.</li>
    <li>A fully grown Decision Tree can memorise its training data (over-fitting). Its &ldquo;confidence&rdquo; is therefore close to 100% and should not be read as certainty.</li>
    <li>Values far outside the range of the training data, or in different units than the training data, give unreliable results.</li>
    <li>The model reflects biases present in its training data. Do not use it as the sole basis for any real decision about a person.</li>
  </ul></section>
{% endblock %}
"""

T["notfound.html"] = r"""{% extends "base.html" %}
{% from "macros.html" import ic, art %}
{% block content %}
<section class="glass panel center" style="max-width:520px;margin:60px auto">
  <h2 style="justify-content:center">Page not found</h2>
  <p>The page you are looking for does not exist.</p><br>
  <a class="btn gold" href="{{ url_for('home') }}">Back to Home</a>
</section>
{% endblock %}
"""

# the "\u2013" sequences above are written inside raw strings; convert them to real characters
T = {k: v.replace("\\u2013", "\u2013") for k, v in T.items()}
app.jinja_env.loader = DictLoader(T)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
