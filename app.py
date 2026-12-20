"""
LOANWISE AI - Loan Approval Prediction (Flask + scikit-learn Decision Tree)

Run locally :  python app.py
Run on Render: gunicorn app:app --bind 0.0.0.0:$PORT

The trained model is loaded from `model(2).pickle` (kept next to this file).
Nothing here is simulated: every result comes from the model's own
predict() / predict_proba() / decision_path().
"""

import glob
import json
import logging
import math
import os
import pickle
import threading
import time
import urllib.parse
import urllib.request
import warnings

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILENAME = "model(2).pickle"
CURRENCY = "\u20b9"  # change this one symbol if your data uses another currency

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("loanwise")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False

# --------------------------------------------------------------------------
# 1. Feature definitions
# --------------------------------------------------------------------------
# The pickle holds ONLY a DecisionTreeClassifier (no preprocessing pipeline), so
# the categorical columns were label-encoded before training.  The pickle does
# not store that mapping.  The mapping below is scikit-learn's LabelEncoder
# (alphabetical) order.  Evidence from the tree itself:
#   * previous_loan_defaults_on_file: single split at 0.5; every training row
#     with code 1 is class 0  ->  1 = "Yes" (defaulted before)
#   * person_home_ownership: approval rate by code is OWN(2) lowest and
#     RENT(3) highest, matching alphabetical MORTGAGE/OTHER/OWN/RENT
# Gender and education have almost no effect on the model's output.
# --------------------------------------------------------------------------
UI = {
    "person_age": dict(
        label="Age (years)", kind="number", section=1, min=18, max=100, step=1,
        integer=True, default=28,
        tip="Applicant's age in whole years (18-100)."),
    "person_gender": dict(
        label="Gender", kind="select", section=1,
        encoding={"Female": 0, "Male": 1}, default="Male",
        tip="Applicant's gender as recorded in the training data."),
    "person_education": dict(
        label="Education", kind="select", section=1,
        encoding={"Associate": 0, "Bachelor": 1, "Doctorate": 2, "High School": 3, "Master": 4},
        order=["High School", "Associate", "Bachelor", "Master", "Doctorate"],
        default="Bachelor", tip="Highest completed education level."),
    "person_income": dict(
        label=f"Annual Income ({CURRENCY})", kind="number", section=1, min=1, max=1_000_000_000,
        step=1, default=80000, money=True,
        tip="Total yearly income before tax."),
    "person_emp_exp": dict(
        label="Employment Experience (years)", short="Employment Experience", unit="years",
        kind="number", section=2, min=0, max=70, step=1, integer=True, default=3,
        tip="Total years of work experience."),
    "person_home_ownership": dict(
        label="Home Ownership", kind="select", section=2,
        encoding={"Mortgage": 0, "Other": 1, "Own": 2, "Rent": 3},
        order=["Rent", "Own", "Mortgage", "Other"], default="Rent",
        tip="Current housing situation."),
    "loan_amnt": dict(
        label=f"Loan Amount ({CURRENCY})", kind="number", section=2, min=1, max=1_000_000_000,
        step=1, default=8000, money=True,
        tip="Amount you want to borrow."),
    "loan_intent": dict(
        label="Loan Intent", kind="select", section=2,
        encoding={"Debt Consolidation": 0, "Education": 1, "Home Improvement": 2,
                  "Medical": 3, "Personal": 4, "Venture": 5},
        order=["Personal", "Education", "Medical", "Venture", "Home Improvement", "Debt Consolidation"],
        default="Personal", tip="Purpose of the loan."),
    "loan_int_rate": dict(
        label="Loan Interest Rate (%)", kind="number", section=2, min=0, max=40, step="any",
        default=7.5, tip="Annual interest rate of the loan, in percent."),
    "loan_percent_income": dict(
        label="Loan Percent Income (%)", kind="number", section=2, min=0, max=100, step="any",
        default=10, percent=True,
        tip="Loan amount as a percentage of annual income (loan amount / income x 100). "
            "Auto-filled from income and loan amount until you edit it."),
    "cb_person_cred_hist_length": dict(
        label="Credit History Length (years)", kind="number", section=3, min=0, max=70, step=1,
        integer=True, default=5, tip="How many years you have had a credit history."),
    "credit_score": dict(
        label="Credit Score", kind="number", section=3, min=300, max=900, step=1,
        integer=True, default=700, tip="Credit bureau score (300-900)."),
    "previous_loan_defaults_on_file": dict(
        label="Previous Loan Defaults", kind="select", section=3,
        encoding={"No": 0, "Yes": 1}, order=["No", "Yes"], default="No",
        tip="Has the applicant ever defaulted on a loan?"),
}

# --------------------------------------------------------------------------
# 2. Load the model and read everything we can from it
# --------------------------------------------------------------------------
MODEL = None
MODEL_ERROR = None
MODEL_PATH = None
FEATURES = []
APPROVED_CLASS = None
META = {}


def find_model_path():
    for name in (MODEL_FILENAME, "model (2).pickle", "model.pickle", "model(2).pkl", "model.pkl"):
        p = os.path.join(BASE_DIR, name)
        if os.path.isfile(p):
            return p
    found = sorted(glob.glob(os.path.join(BASE_DIR, "*.pickle")) + glob.glob(os.path.join(BASE_DIR, "*.pkl")))
    return found[0] if found else None


def load_model():
    global MODEL, MODEL_ERROR, MODEL_PATH, FEATURES, APPROVED_CLASS, META
    try:
        MODEL_PATH = find_model_path()
        if not MODEL_PATH:
            raise FileNotFoundError(
                f"'{MODEL_FILENAME}' was not found next to app.py. Upload it to the project folder.")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with open(MODEL_PATH, "rb") as fh:
                model = pickle.load(fh)
        for w in caught:
            log.warning("While loading model: %s", w.message)

        if not hasattr(model, "predict"):
            raise TypeError(f"The pickle holds a {type(model).__name__}, which has no predict() method.")
        if not hasattr(model, "tree_"):
            raise TypeError(f"Expected a DecisionTreeClassifier, found {type(model).__name__}.")

        names = getattr(model, "feature_names_in_", None)
        if names is None:
            raise ValueError("The model does not store its feature names, so the correct input "
                             "order cannot be verified. Retrain it using a pandas DataFrame.")
        names = [str(n) for n in names]
        unknown = [n for n in names if n not in UI]
        if unknown or len(names) != int(model.n_features_in_):
            raise ValueError(f"Model expects features this app does not know: {unknown}")

        classes = list(model.classes_)
        if 1 not in classes:
            raise ValueError(f"Unexpected target classes {classes}; expected 0/1 (1 = approved).")

        tree = model.tree_
        ranges = {}
        for i, n in enumerate(names):
            th = tree.threshold[tree.feature == i]
            if len(th):
                ranges[n] = (float(th.min()), float(th.max()))
        imp = model.feature_importances_
        top = sorted(zip(names, imp), key=lambda x: -x[1])

        MODEL, FEATURES, APPROVED_CLASS = model, names, 1
        META = dict(
            ranges=ranges,
            importance=[dict(name=n, label=UI[n].get("short", UI[n]["label"].split(" (")[0]),
                             value=float(v)) for n, v in top],
            depth=int(model.get_depth()), leaves=int(model.get_n_leaves()),
            nodes=int(tree.node_count), n_features=len(names), has_proba=hasattr(model, "predict_proba"),
        )
        log.info("Model loaded from %s | features=%s | classes=%s", MODEL_PATH, names, classes)
    except Exception as exc:  # keep the site up and explain what is wrong
        MODEL, MODEL_ERROR = None, f"{type(exc).__name__}: {exc}"
        log.exception("Model failed to load")


load_model()

# --------------------------------------------------------------------------
# 3. Validation, prediction, explanation
# --------------------------------------------------------------------------


def fmt_num(v, spec):
    if spec.get("money"):
        return f"{CURRENCY}{v:,.0f}"
    if spec.get("percent"):
        return f"{v * 100:.1f}%"
    if spec.get("integer"):
        return f"{v:,.0f}"
    return f"{v:g}"


def parse_input(data):
    """Return (values_by_feature, errors_by_feature, display_by_feature)."""
    values, errors, display = {}, {}, {}
    for name in FEATURES:
        spec, raw = UI[name], data.get(name)
        if raw is None or str(raw).strip() == "":
            errors[name] = "This field is required."
            continue
        if spec["kind"] == "select":
            raw = str(raw).strip()
            if raw not in spec["encoding"]:
                errors[name] = "Please choose one of the listed options."
                continue
            values[name], display[name] = float(spec["encoding"][raw]), raw
            continue
        try:
            v = float(str(raw).replace(",", "").strip())
        except ValueError:
            errors[name] = "Enter a valid number."
            continue
        if not math.isfinite(v):
            errors[name] = "Enter a valid number."
        elif v < spec["min"] or v > spec["max"]:
            errors[name] = f"Must be between {spec['min']:,} and {spec['max']:,}."
        elif spec.get("integer") and v != int(v):
            errors[name] = "Enter a whole number."
        else:
            values[name] = v / 100.0 if spec.get("percent") else v
            display[name] = v
    return values, errors, display


def soft_warnings(values):
    """Plausibility checks. They never block a prediction."""
    out = []
    for name, (lo, hi) in META["ranges"].items():
        spec = UI[name]
        if spec["kind"] != "number" or name not in values:
            continue
        v = values[name]
        if v < lo or v > hi:
            out.append(f"{spec['label'].split(' (')[0]} is outside the range the model's decision splits "
                       f"cover ({fmt_num(lo, spec)} to {fmt_num(hi, spec)}), so this result may be less reliable.")
    inc, amt, pct = values.get("person_income"), values.get("loan_amnt"), values.get("loan_percent_income")
    if inc and amt is not None and pct is not None and abs(amt / inc - pct) > 0.02:
        out.append(f"Loan Percent Income is {pct * 100:.1f}% but Loan Amount / Income is "
                   f"{amt / inc * 100:.1f}%. They normally match.")
    age, exp, hist = values.get("person_age"), values.get("person_emp_exp"), values.get("cb_person_cred_hist_length")
    if age is not None and exp is not None and exp > age - 14:
        out.append("Employment experience looks too long for this age.")
    if age is not None and hist is not None and hist > age - 16:
        out.append("Credit history looks too long for this age.")
    return out


def decision_path(X_df, display):
    tree = MODEL.tree_
    ind = MODEL.decision_path(X_df)
    nodes = ind.indices[ind.indptr[0]:ind.indptr[1]]
    xv = X_df.to_numpy(dtype=np.float32)[0]
    steps = []
    for nid in nodes[:-1]:
        f, th = int(tree.feature[nid]), float(tree.threshold[nid])
        name, spec = FEATURES[f], UI[FEATURES[f]]
        left = bool(xv[f] <= th)
        if spec["kind"] == "select":
            shown, thr = str(display[name]), f"code {xv[f]:g} {'<=' if left else '>'} {th:g}"
        elif spec.get("percent"):
            shown, thr = f"{xv[f] * 100:.1f}%", f"{'<=' if left else '>'} {th * 100:.1f}%"
        else:
            shown, thr = fmt_num(float(xv[f]), spec), f"{'<=' if left else '>'} {fmt_num(th, spec) if spec.get('money') else f'{th:g}'}"
        steps.append(dict(label=spec["label"].split(" (")[0], value=shown, rule=thr))
    leaf = int(nodes[-1])
    return steps, int(tree.n_node_samples[leaf])


def run_prediction(data):
    values, errors, display = parse_input(data)
    if errors:
        return dict(ok=False, errors=errors, message="Please fix the highlighted fields."), 400
    X = pd.DataFrame([[values[n] for n in FEATURES]], columns=FEATURES, dtype="float64")
    pred = MODEL.predict(X)[0]
    approved = bool(pred == APPROVED_CLASS)
    result = dict(ok=True, approved=approved, label="Loan Approved" if approved else "Loan Not Approved",
                  predicted_class=int(pred), warnings=soft_warnings(values))
    if META["has_proba"]:
        proba = MODEL.predict_proba(X)[0]
        classes = list(MODEL.classes_)
        p_app = float(proba[classes.index(APPROVED_CLASS)])
        result["probability"] = dict(approved=p_app, rejected=1.0 - p_app,
                                     predicted=p_app if approved else 1.0 - p_app)
    steps, leaf_n = decision_path(X, display)
    result["path"] = dict(steps=steps, total=len(steps), leaf_samples=leaf_n)
    return result, 200


# --------------------------------------------------------------------------
# 4. Background photo (fetched once by the server, cached, served from our own
#    domain so ad-blockers / hotlink rules in the browser cannot break it)
# --------------------------------------------------------------------------
_WM = "https://commons.wikimedia.org/wiki/Special:FilePath/"
BG_CANDIDATES = [
    _WM + urllib.parse.quote("Highlight Towers Munich, February 2017 -01.jpg") + "?width=1920",
    _WM + urllib.parse.quote("More London Office Development at Dusk, London, UK - Diliff.jpg") + "?width=2200",
    _WM + urllib.parse.quote("Toronto - ON - Skyline10.jpg") + "?width=1920",
    "https://unsplash.com/photos/LHkYTztLqUc/download?force=true&w=1920",
    "https://images.pexels.com/photos/2295433/pexels-photo-2295433.jpeg?auto=compress&cs=tinysrgb&w=1920",
]
_bg = {"data": None, "type": None, "last_try": 0.0}
_bg_lock = threading.Lock()


def fetch_bg():
    """Return (bytes, content_type) of the first candidate photo that downloads, else (None, None)."""
    urls = ([os.environ["BG_IMAGE_URL"]] if os.environ.get("BG_IMAGE_URL") else []) + BG_CANDIDATES
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "LoanwiseAI/1.0 (Flask portfolio app)", "Accept": "image/*"})
            with urllib.request.urlopen(req, timeout=10) as resp:
                ctype = resp.headers.get_content_type()
                data = resp.read(8 * 1024 * 1024 + 1)
            if ctype.startswith("image/") and 20_000 < len(data) <= 8 * 1024 * 1024:
                log.info("Background photo loaded from %s (%d KB)", url.split("?")[0], len(data) // 1024)
                return data, ctype
        except Exception as exc:
            log.warning("Background photo candidate failed (%s): %s", url.split("?")[0], exc)
    return None, None


# --------------------------------------------------------------------------
# 5. Routes
# --------------------------------------------------------------------------


def boot_payload():
    fields = []
    for n in FEATURES or list(UI):
        s = UI[n]
        f = dict(name=n, label=s["label"], kind=s["kind"], section=s["section"], tip=s["tip"],
                 default=s["default"], integer=bool(s.get("integer")), percent=bool(s.get("percent")))
        if s["kind"] == "select":
            f["options"] = s.get("order") or list(s["encoding"])
        else:
            f.update(min=s["min"], max=s["max"], step=s["step"], money=bool(s.get("money")))
            if n in META.get("ranges", {}):
                lo, hi = META["ranges"][n]
                f["seen"] = [lo * 100, hi * 100] if s.get("percent") else [lo, hi]
        fields.append(f)
    return dict(fields=fields, meta=META, model_error=MODEL_ERROR, currency=CURRENCY)


@app.get("/")
def index():
    boot = json.dumps(boot_payload(), ensure_ascii=False).replace("</", "<\\/")
    return Response(PAGE.replace("__BOOT__", boot), mimetype="text/html")


@app.get("/bg-photo")
def bg_photo():
    with _bg_lock:
        if _bg["data"] is None and time.time() - _bg["last_try"] > 300:
            _bg["last_try"] = time.time()
            _bg["data"], _bg["type"] = fetch_bg()
        data, ctype = _bg["data"], _bg["type"]
    if not data:
        return Response("no background photo available", status=404)
    return Response(data, mimetype=ctype, headers={"Cache-Control": "public, max-age=86400"})


@app.post("/predict")
def predict():
    if MODEL is None:
        return jsonify(ok=False, message="The prediction model could not be loaded. " + (MODEL_ERROR or "")), 503
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(ok=False, message="Invalid request. Please submit the form again."), 400
    try:
        body, status = run_prediction(data)
        return jsonify(body), status
    except Exception:
        log.exception("Prediction failed")
        return jsonify(ok=False, message="Something went wrong while predicting. Please check your inputs and try again."), 500


@app.get("/health")
def health():
    return jsonify(status="ok" if MODEL else "model_not_loaded", model_loaded=MODEL is not None,
                   error=MODEL_ERROR), (200 if MODEL else 503)


# --------------------------------------------------------------------------
# 6. Front-end (single self-contained page)
# --------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>LOANWISE AI - Loan Approval Prediction</title>
<meta name="theme-color" content="#0F3039">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%231A4C59'/%3E%3Cpath d='M12 26L32 14l20 12zM17 31v15M27 31v15M37 31v15M47 31v15M10 51h44' stroke='%23C18652' stroke-width='4' fill='none' stroke-linecap='round' stroke-linejoin='round'/%3E%3C/svg%3E">
<meta name="description" content="Instant loan eligibility prediction using a Decision Tree machine learning model.">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
:root{
  --teal:#1A4C59; --caramel:#C18652; --sand:#E9C5A2; --cream:#FFEED9;
  --teal-dark:#0F3039;            /* shade of Deep Teal for header / panels */
  --teal-panel:rgba(15,48,57,.88);
  --line:rgba(233,197,162,.22);
  --ok:#9BD8A6; --bad:#F0907B;    /* status indicators only */
}
*{box-sizing:border-box;margin:0;padding:0}
html{scroll-behavior:smooth}
body{font-family:'Poppins',system-ui,-apple-system,'Segoe UI',Roboto,Arial,sans-serif;background:var(--teal-dark);color:var(--cream);line-height:1.5;overflow-x:hidden;min-height:100vh}
svg.ic{width:1.25em;height:1.25em;fill:none;stroke:currentColor;stroke-width:1.7;stroke-linecap:round;stroke-linejoin:round;flex:none}

/* ---------- header ---------- */
header{position:sticky;top:0;z-index:50;background:var(--teal-dark);border-bottom:1px solid var(--line);padding:14px clamp(16px,3.5vw,48px);display:flex;align-items:center;justify-content:space-between;gap:16px}
.brand{display:flex;align-items:center;gap:14px}
.brand .logo{width:52px;height:52px;color:var(--caramel)}
.brand h1{font-size:clamp(22px,3vw,32px);font-weight:600;letter-spacing:.04em;color:var(--caramel);line-height:1.05}
.brand p{font-size:clamp(12px,1.4vw,15px);color:var(--cream)}
.badge{display:flex;align-items:center;gap:12px;padding:10px 18px;border:1px solid var(--line);border-radius:12px;background:rgba(26,76,89,.45);font-size:13px;line-height:1.3}
.badge svg{width:34px;height:34px;color:var(--caramel)}
.badge small{display:block;color:var(--sand);font-size:12px}
.badge b{font-weight:500;font-size:15px}

/* ---------- stage (photo background) ---------- */
.stage{position:relative;isolation:isolate;overflow:hidden}
.stage-skyline,.stage-photo,.stage-overlay{position:absolute;inset:0;z-index:-3}
.stage-skyline{background:linear-gradient(180deg,#123943 0%,#0F3039 100%)}
.stage-skyline svg{position:absolute;inset:0;width:100%;height:100%}
.stage-photo{inset:-24px;z-index:-2;background-size:cover;background-position:center top;opacity:0;transition:opacity 1.2s ease;filter:blur(4px) saturate(.9)}
.stage-photo.on{opacity:1}
.stage.has-photo .stage-overlay{background:radial-gradient(ellipse at 50% 22%,rgba(15,48,57,.50) 0%,rgba(15,48,57,.30) 70%),linear-gradient(180deg,rgba(15,48,57,.62) 0%,rgba(26,76,89,.58) 50%,rgba(10,35,43,.90) 100%)}
.stage-overlay{z-index:-1;background:radial-gradient(ellipse at 50% 22%,rgba(15,48,57,.55) 0%,rgba(15,48,57,.10) 65%),linear-gradient(180deg,rgba(15,48,57,.30) 0%,rgba(15,48,57,.30) 50%,rgba(10,35,43,.80) 100%)}

/* ---------- hero ---------- */
.hero{text-align:center;padding:clamp(24px,4vw,44px) 20px 26px;position:relative;z-index:2}
.pill{display:inline-block;padding:5px 16px;border:1px solid var(--caramel);border-radius:8px;color:var(--caramel);background:rgba(193,134,82,.14);font-size:14px;font-weight:500;letter-spacing:.04em}
.hero h2{font-size:clamp(32px,5.4vw,58px);font-weight:600;color:var(--cream);margin:14px 0 8px;letter-spacing:-.01em;line-height:1.1}
.hero p.sub{font-size:clamp(15px,1.9vw,20px);max-width:620px;margin:0 auto;color:var(--cream)}
.hero p.sub em{font-style:normal;color:var(--caramel);font-weight:600}
.chips{display:flex;justify-content:center;flex-wrap:wrap;gap:12px 40px;margin-top:22px;font-size:15px}
.chips span{display:flex;align-items:center;gap:9px}
.chips svg{color:var(--caramel);width:22px;height:22px}

/* ---------- layout ---------- */
.layout{position:relative;z-index:2;display:grid;grid-template-columns:minmax(0,1.58fr) minmax(0,1fr);gap:24px;max-width:1240px;margin:0 auto;padding:6px 24px 44px;align-items:start}
.card-form{background:var(--cream);color:var(--teal);border-radius:22px;padding:26px 28px 18px;box-shadow:0 24px 60px rgba(0,0,0,.4)}
.sec{padding:4px 0 8px}
.sec+.sec{border-top:1px solid rgba(26,76,89,.13);margin-top:12px;padding-top:16px}
.sec h3{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:600;margin-bottom:14px}
.sec h3 svg{color:var(--teal);width:24px;height:24px}
.grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px 14px}
.grid .span2{grid-column:span 2}
.field label{display:flex;align-items:center;gap:6px;font-size:13px;font-weight:500;margin-bottom:6px;color:var(--teal)}
.field label small{font-weight:400;opacity:.8}
.field label .lt{min-width:0}
.tip{position:relative;display:inline-flex;color:var(--caramel);cursor:help}
.tip svg{width:15px;height:15px}
.tip::after{content:attr(data-tip);position:absolute;left:50%;bottom:calc(100% + 8px);transform:translateX(-50%) translateY(4px);width:max-content;max-width:230px;background:var(--teal);color:var(--cream);font-size:12px;font-weight:400;line-height:1.4;padding:8px 10px;border-radius:8px;opacity:0;pointer-events:none;transition:.18s;z-index:20;box-shadow:0 8px 20px rgba(0,0,0,.3)}
.tip:hover::after,.tip:focus::after{opacity:1;transform:translateX(-50%)}
.field input,.field select{width:100%;height:44px;padding:0 12px;font:inherit;font-size:14px;color:var(--teal);background:var(--cream);border:1px solid rgba(26,76,89,.28);border-radius:10px;outline:none;transition:border-color .15s,box-shadow .15s,transform .15s}
.field select{appearance:none;-webkit-appearance:none;padding-right:34px;cursor:pointer;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='%231A4C59' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right 11px center;background-size:15px}
.field input::placeholder{color:rgba(26,76,89,.45)}
.field input:hover,.field select:hover{border-color:var(--caramel)}
.field input:focus,.field select:focus{border-color:var(--caramel);box-shadow:0 0 0 3px rgba(193,134,82,.30)}
.field.err input,.field.err select{border-color:#B5473A;box-shadow:0 0 0 3px rgba(181,71,58,.15);animation:shake .3s}
.field .msg{display:none;font-size:11.5px;color:#9C3B2F;margin-top:4px;line-height:1.3}
.field.err .msg{display:block}
@keyframes shake{25%{transform:translateX(-3px)}75%{transform:translateX(3px)}}
.actions{display:flex;justify-content:center;gap:18px;margin:20px 0 12px;flex-wrap:wrap}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:10px;height:48px;border-radius:10px;font:inherit;font-size:16px;font-weight:500;cursor:pointer;transition:transform .15s,box-shadow .15s,background .15s;border:1px solid var(--caramel)}
.btn svg{width:20px;height:20px}
.btn-reset{min-width:150px;background:transparent;color:var(--teal)}
.btn-reset:hover{background:rgba(193,134,82,.16);transform:translateY(-1px)}
.btn-go{min-width:280px;background:var(--caramel);color:var(--teal);font-weight:600;box-shadow:0 8px 22px rgba(193,134,82,.45)}
.btn-go:hover{transform:translateY(-2px);box-shadow:0 12px 28px rgba(193,134,82,.55);background:#CB9160}
.btn:active{transform:translateY(0)}
.btn:focus-visible{outline:3px solid var(--teal);outline-offset:2px}
.btn[disabled]{opacity:.8;cursor:progress;transform:none}
.spin{width:18px;height:18px;border:2.5px solid rgba(26,76,89,.3);border-top-color:var(--teal);border-radius:50%;animation:rot .7s linear infinite}
@keyframes rot{to{transform:rotate(360deg)}}
.safe{display:flex;align-items:center;justify-content:center;gap:8px;font-size:12px;color:rgba(26,76,89,.8);border-top:1px solid rgba(26,76,89,.13);padding-top:12px}
.safe svg{width:15px;height:15px}

/* ---------- right column ---------- */
.side{display:flex;flex-direction:column;gap:18px;min-width:0}
.panel{background:var(--teal-panel);border:1px solid var(--line);border-radius:18px;padding:18px 20px;backdrop-filter:blur(6px);box-shadow:0 18px 44px rgba(0,0,0,.35)}
.panel h3{display:flex;align-items:center;gap:12px;font-size:18px;font-weight:500;margin-bottom:12px}
.panel h3 svg{color:var(--caramel);width:26px;height:26px}
.result-box{border:1px solid var(--line);border-radius:10px;padding:16px;min-height:118px;display:flex;align-items:center;gap:18px;background:rgba(15,48,57,.55)}
.r-icon{width:78px;height:78px;border-radius:50%;flex:none;display:grid;place-items:center;border:3px solid var(--sand);color:var(--sand);background:rgba(233,197,162,.08)}
.r-icon svg{width:36px;height:36px;stroke-width:2.4}
.r-title{font-size:clamp(22px,2.6vw,29px);font-weight:500;line-height:1.15}
.r-text{font-size:14px;color:var(--cream);margin-top:6px;line-height:1.45}
.state-ok .r-icon{border-color:var(--ok);color:var(--ok);background:rgba(155,216,166,.10);box-shadow:0 0 0 6px rgba(155,216,166,.08)}
.state-ok .r-title{color:var(--ok)}
.state-bad .r-icon{border-color:var(--bad);color:var(--bad);background:rgba(240,144,123,.10);box-shadow:0 0 0 6px rgba(240,144,123,.08)}
.state-bad .r-title{color:var(--bad)}
.pop{animation:pop .5s cubic-bezier(.2,1.3,.4,1)}
@keyframes pop{from{opacity:0;transform:scale(.92) translateY(8px)}to{opacity:1;transform:none}}
.draw path{stroke-dasharray:40;stroke-dashoffset:40;animation:draw .6s .25s ease forwards}
@keyframes draw{to{stroke-dashoffset:0}}
.loading .result-box{position:relative;overflow:hidden}
.loading .result-box::after{content:"";position:absolute;inset:0;background:linear-gradient(100deg,transparent 20%,rgba(233,197,162,.16) 50%,transparent 80%);animation:shimmer 1.1s infinite}
@keyframes shimmer{from{transform:translateX(-100%)}to{transform:translateX(100%)}}
.conf{margin-top:14px;display:none}
.conf.show{display:block;animation:pop .5s}
.conf .row{display:flex;justify-content:space-between;align-items:center;font-size:14px;margin-bottom:8px}
.conf .row span:first-child{display:flex;align-items:center;gap:6px}
.conf .row .tip{color:var(--sand)}
.conf .row .tip::after{background:var(--cream);color:var(--teal);left:0;transform:translateX(0) translateY(4px);max-width:260px}
.conf .row .tip:hover::after{transform:translateX(0)}
.bar{height:8px;border-radius:99px;background:rgba(233,197,162,.18);overflow:hidden}
.bar i{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,var(--caramel),var(--sand));transition:width 1s cubic-bezier(.2,.8,.2,1)}
.conf small{display:block;margin-top:6px;font-size:12px;color:var(--sand)}
.note{display:flex;gap:12px;align-items:flex-start;border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin-top:14px;font-size:12.5px;color:var(--cream);background:rgba(15,48,57,.45)}
.note svg{width:22px;height:22px;color:var(--sand);margin-top:1px}
.warns{display:none;margin-top:12px;border-left:3px solid var(--caramel);background:rgba(193,134,82,.12);border-radius:0 8px 8px 0;padding:9px 12px;font-size:12.5px}
.warns.show{display:block}
.warns li{margin-left:16px;margin-bottom:3px}
details.path{display:none;margin-top:12px;font-size:12.5px}
details.path.show{display:block}
details.path summary{cursor:pointer;color:var(--sand);font-weight:500;padding:4px 0;list-style:none}
details.path summary::before{content:"\25B8  "}
details.path[open] summary::before{content:"\25BE  "}
details.path ol{margin:6px 0 0 20px;color:var(--cream)}
details.path li{margin-bottom:3px}
details.path li b{color:var(--sand);font-weight:500}
details.path .foot{margin-top:6px;color:var(--sand);font-size:12px}
.again{display:none;margin-top:12px;background:none;border:none;color:var(--sand);font:inherit;font-size:13px;text-decoration:underline;cursor:pointer}
.again.show{display:inline-block}
.again:hover{color:var(--caramel)}
.errbox{display:none;margin-top:12px;padding:10px 12px;border-radius:8px;background:rgba(240,144,123,.14);border:1px solid rgba(240,144,123,.5);font-size:13px;color:var(--cream)}
.errbox.show{display:block}

.how{display:grid;grid-template-columns:1fr auto;gap:12px 16px;align-items:center}
.how p{font-size:13px;color:var(--cream);line-height:1.6}
.how svg.tree{width:118px;height:auto}
.how .imp{grid-column:1/-1;border-top:1px solid var(--line);padding-top:12px}
.imp h4{font-size:12.5px;font-weight:500;color:var(--sand);margin-bottom:8px}
.imp .r{display:grid;grid-template-columns:150px 1fr 48px;gap:8px;align-items:center;font-size:12px;margin-bottom:5px}
.imp .r .b{height:6px;border-radius:99px;background:rgba(233,197,162,.16);overflow:hidden}
.imp .r .b i{display:block;height:100%;background:var(--caramel);border-radius:99px}
.imp .r span:last-child{text-align:right;color:var(--sand)}
.imp small{display:block;margin-top:6px;font-size:11px;color:rgba(255,238,217,.7)}

.strip{display:grid;grid-template-columns:repeat(4,1fr);border:1px solid var(--line);border-radius:14px;background:var(--teal-panel);padding:12px 8px}
.strip div{display:flex;align-items:center;gap:6px;padding:2px 6px;font-size:11px;line-height:1.25;border-left:1px solid var(--line)}
.strip div:first-child{border-left:none}
.strip svg{width:22px;height:22px;color:var(--caramel)}
.strip b{display:block;font-weight:500;font-size:11.5px;line-height:1.2;color:var(--cream)}
.strip small{display:block;color:var(--sand);font-size:10px;line-height:1.25}

footer{position:relative;z-index:2;background:var(--teal-dark);border-top:1px solid var(--line);text-align:center;padding:20px;font-size:13.5px;color:var(--cream)}
.banner{background:#7a2f25;color:#fff;padding:10px 20px;text-align:center;font-size:14px;display:none}
.banner.show{display:block}

/* ---------- floating illustrations ---------- */
.float{position:absolute;z-index:1;pointer-events:none;filter:drop-shadow(0 14px 18px rgba(0,0,0,.4));animation:float var(--d,7s) ease-in-out var(--dl,0s) infinite;--r:0deg}
.float svg{width:100%;height:auto;display:block;transition:transform .25s ease-out;transform:translate(calc(var(--px,0)*var(--k,10)*1px),calc(var(--py,0)*var(--k,10)*1px))}
.f-doc{--k:16}.f-house{--k:-14}.f-coin2{--k:-18}.f-card{--k:-10}.f-pie{--k:12}.f-coin1{--k:20}
@keyframes float{0%,100%{transform:translateY(0) rotate(var(--r))}50%{transform:translateY(-16px) rotate(calc(var(--r) + 4deg))}}
.f-coin1{left:4.2%;top:40px;width:96px;--r:-14deg;--d:6.5s}
.f-doc{left:11%;top:96px;width:150px;--r:10deg;--d:8s;--dl:-2s}
.f-pie{left:2.8%;top:262px;width:116px;--r:-8deg;--d:7.5s;--dl:-1s}
.f-house{right:4.2%;top:34px;width:140px;--r:4deg;--d:7s;--dl:-3s}
.f-coin2{right:8.5%;top:178px;width:122px;--r:10deg;--d:8.5s;--dl:-4s}
.f-card{right:2%;top:296px;width:156px;--r:12deg;--d:9s;--dl:-2s;z-index:3}
.f-growth{left:1.6%;bottom:90px;width:84px;--r:0deg;--d:8s;--dl:-5s;opacity:.9}
.spark{position:absolute;z-index:1;width:4px;height:4px;border-radius:50%;background:var(--sand);box-shadow:0 0 10px 3px rgba(233,197,162,.65);animation:tw var(--t,3s) ease-in-out var(--s,0s) infinite;pointer-events:none}
@keyframes tw{0%,100%{opacity:.15;transform:scale(.7)}50%{opacity:1;transform:scale(1.3)}}
.links{position:absolute;inset:0;z-index:1;width:100%;height:100%;pointer-events:none}
.links path{fill:none;stroke:var(--caramel);stroke-width:1.2;stroke-dasharray:3 7;opacity:.55;animation:dash 14s linear infinite}
@keyframes dash{to{stroke-dashoffset:-200}}

/* ---------- responsive ---------- */
@media (max-width:1399px){.f-pie,.f-card,.f-growth{display:none}}
@media (max-width:1100px){
  .f-doc,.f-house{display:none}
  .f-coin1{left:2%;width:64px}.f-coin2{right:2%;top:80px;width:70px}
  .layout{grid-template-columns:1fr;max-width:820px}
  .grid{grid-template-columns:repeat(2,minmax(0,1fr))}
  .grid .span2{grid-column:span 2}
}
@media (max-width:680px){
  header{flex-wrap:wrap;justify-content:center;text-align:left}
  .badge{width:100%;justify-content:center}
  .f-coin2,.links{display:none}.f-coin1{width:50px;top:24px;opacity:.7}
  .layout{padding:4px 12px 32px}
  .card-form{padding:20px 16px 14px;border-radius:18px}
  .grid{grid-template-columns:1fr}.grid .span2{grid-column:auto}
  .btn{width:100%}.btn-go{min-width:0}.actions{gap:12px}
  .strip{grid-template-columns:1fr 1fr;gap:10px 0}
  .strip div:nth-child(3){border-left:none}
  .result-box{flex-direction:column;text-align:center}
  .imp .r{grid-template-columns:110px 1fr 44px}
  .how{grid-template-columns:1fr}.how svg.tree{margin:0 auto}
}
@media (prefers-reduced-motion:reduce){.float,.spark,.links path{animation:none}*{transition:none!important}}
</style>
</head>
<body>
<noscript><p style="padding:12px;text-align:center;background:#C18652;color:#1A4C59">Please enable JavaScript to use LOANWISE AI.</p></noscript>

<!-- icon sprite -->
<svg width="0" height="0" style="position:absolute" aria-hidden="true">
  <symbol id="i-bank" viewBox="0 0 24 24"><path d="M3 9l9-5.5L21 9z"/><path d="M4 9h16M5.5 11v7M9.8 11v7M14.2 11v7M18.5 11v7M3 20.5h18M2 22h20"/></symbol>
  <symbol id="i-tree" viewBox="0 0 24 24"><circle cx="12" cy="5" r="2.3"/><circle cx="6" cy="14" r="2.3"/><circle cx="18" cy="14" r="2.3"/><path d="M12 7.3v2.2M12 9.5H6v2.2M12 9.5h6v2.2M6 16.3v3.2M18 16.3v3.2"/><rect x="4.2" y="19.5" width="3.6" height="2.5" rx=".6"/><rect x="16.2" y="19.5" width="3.6" height="2.5" rx=".6"/></symbol>
  <symbol id="i-user" viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.4 3.6-7 8-7s8 2.6 8 7z"/></symbol>
  <symbol id="i-brief" viewBox="0 0 24 24"><rect x="3" y="7" width="18" height="13" rx="2"/><path d="M9 7V5a2 2 0 0 1 2-2h2a2 2 0 0 1 2 2v2M3 13h18M11 13v2h2v-2"/></symbol>
  <symbol id="i-card" viewBox="0 0 24 24"><rect x="2.5" y="5" width="19" height="14" rx="2.5"/><path d="M2.5 10h19M6 15h4"/></symbol>
  <symbol id="i-shield" viewBox="0 0 24 24"><path d="M12 3l7 3v5c0 5-3 8.5-7 10-4-1.5-7-5-7-10V6z"/><path d="M9 12l2 2 4-4"/></symbol>
  <symbol id="i-bolt" viewBox="0 0 24 24"><path d="M13 2L4 14h7l-1 8 9-12h-7z"/></symbol>
  <symbol id="i-lock" viewBox="0 0 24 24"><rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V8a4 4 0 0 1 8 0v3"/><circle cx="12" cy="16" r="1"/></symbol>
  <symbol id="i-chart" viewBox="0 0 24 24"><path d="M3 21h18M3 16l6-6 4 4 8-8"/><path d="M15 6h6v6"/></symbol>
  <symbol id="i-info" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 11v5.5M12 7.6v.1"/></symbol>
  <symbol id="i-rocket" viewBox="0 0 24 24"><path d="M5 15c-1 2-1 4-1 5 1 0 3 0 5-1"/><path d="M9 15l-3-3c1-3 4-6 9-8 3-1 5-1 5-1s0 2-1 5c-2 5-5 8-8 9z"/><circle cx="15" cy="9" r="1.5"/></symbol>
  <symbol id="i-reset" viewBox="0 0 24 24"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></symbol>
  <symbol id="i-clip" viewBox="0 0 24 24"><rect x="5" y="4" width="14" height="17" rx="2"/><path d="M9 4h6v3H9zM9 12h6M9 16h6"/></symbol>
  <symbol id="i-target" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.2"/></symbol>
  <symbol id="i-check" viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></symbol>
  <symbol id="i-x" viewBox="0 0 24 24"><path d="M6 6l12 12M18 6L6 18"/></symbol>
  <symbol id="i-glass" viewBox="0 0 24 24"><path d="M6 3h12M6 21h12M7 3c0 5 5 6 5 9s-5 4-5 9M17 3c0 5-5 6-5 9s5 4 5 9"/></symbol>
</svg>

<header>
  <div class="brand">
    <svg class="ic logo"><use href="#i-bank"/></svg>
    <div><h1>LOANWISE AI</h1><p>Smart Loan Decisions, Better Tomorrow</p></div>
  </div>
  <div class="badge"><svg class="ic"><use href="#i-tree"/></svg><div><small>Powered by</small><b>Decision Tree Classifier</b></div></div>
</header>
<div class="banner" id="banner"></div>

<div class="stage" id="stage">
  <div class="stage-skyline">
    <svg viewBox="0 0 1600 1100" preserveAspectRatio="xMidYMin slice" aria-hidden="true">
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#215c6a"/><stop offset=".55" stop-color="#14414c"/><stop offset="1" stop-color="#0F3039"/></linearGradient>
        <linearGradient id="glass" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#2d6a79"/><stop offset=".5" stop-color="#1b505d"/><stop offset="1" stop-color="#12404b"/></linearGradient>
        <linearGradient id="glassR" x1="1" y1="0" x2="0" y2="0"><stop offset="0" stop-color="#2d6a79"/><stop offset=".5" stop-color="#1b505d"/><stop offset="1" stop-color="#12404b"/></linearGradient>
        <pattern id="wA" width="46" height="62" patternUnits="userSpaceOnUse"><rect width="46" height="62" fill="none"/>
          <rect x="5" y="6" width="15" height="22" fill="#E9C5A2" opacity=".75"/><rect x="26" y="6" width="15" height="22" fill="#0F3039" opacity=".55"/>
          <rect x="5" y="36" width="15" height="20" fill="#0F3039" opacity=".5"/><rect x="26" y="36" width="15" height="20" fill="#FFEED9" opacity=".6"/></pattern>
        <pattern id="wB" width="46" height="62" patternUnits="userSpaceOnUse"><rect width="46" height="62" fill="none"/>
          <rect x="5" y="6" width="15" height="22" fill="#0F3039" opacity=".5"/><rect x="26" y="6" width="15" height="22" fill="#C18652" opacity=".8"/>
          <rect x="5" y="36" width="15" height="20" fill="#E9C5A2" opacity=".65"/><rect x="26" y="36" width="15" height="20" fill="#0F3039" opacity=".55"/></pattern>
        <filter id="b3" x="-5%" y="-5%" width="110%" height="110%"><feGaussianBlur stdDeviation="3.5"/></filter>
        <filter id="b9"><feGaussianBlur stdDeviation="13"/></filter>
        <filter id="b16"><feGaussianBlur stdDeviation="22"/></filter>
      </defs>
      <rect width="1600" height="1100" fill="url(#sky)"/>
      <g filter="url(#b16)" opacity=".75" fill="#2f6d7c">
        <rect x="330" y="140" width="120" height="900"/><rect x="470" y="260" width="150" height="800"/><rect x="980" y="180" width="140" height="900"/><rect x="1130" y="300" width="130" height="800"/><rect x="640" y="380" width="170" height="700"/>
      </g>
      <g filter="url(#b9)">
        <polygon points="0,-40 330,40 330,1100 0,1100" fill="url(#glass)"/><polygon points="0,-40 330,40 330,1100 0,1100" fill="url(#wA)" opacity="1"/>
        <polygon points="1600,-40 1270,40 1270,1100 1600,1100" fill="url(#glassR)"/><polygon points="1600,-40 1270,40 1270,1100 1600,1100" fill="url(#wB)" opacity="1"/>
        <rect x="330" y="330" width="190" height="800" fill="url(#glass)"/><rect x="330" y="330" width="190" height="800" fill="url(#wB)" opacity=".7"/>
        <rect x="1080" y="280" width="190" height="820" fill="url(#glassR)"/><rect x="1080" y="280" width="190" height="820" fill="url(#wA)" opacity=".7"/>
      </g>
      <g filter="url(#b3)" opacity=".9">
        <polygon points="0,-20 230,60 230,1100 0,1100" fill="none"/>
      </g>
      <g filter="url(#b9)" fill="#E9C5A2">
        <circle cx="120" cy="420" r="9" opacity=".55"/><circle cx="260" cy="610" r="13" opacity=".35"/><circle cx="470" cy="250" r="8" opacity=".5"/><circle cx="560" cy="700" r="16" opacity=".25"/>
        <circle cx="1030" cy="330" r="10" opacity=".45"/><circle cx="1180" cy="760" r="15" opacity=".3"/><circle cx="1420" cy="480" r="11" opacity=".5"/><circle cx="1500" cy="860" r="18" opacity=".25"/>
        <circle cx="800" cy="900" r="22" opacity=".18"/><circle cx="700" cy="560" r="12" opacity=".25"/><circle cx="900" cy="640" r="9" opacity=".3"/>
      </g>
    </svg>
  </div>
  <div class="stage-photo" id="photo"></div>
  <div class="stage-overlay"></div>

  <!-- connecting lines + particles -->
  <svg class="links" viewBox="0 0 1200 700" preserveAspectRatio="none" aria-hidden="true">
    <path d="M110 80 C 190 40, 260 120, 300 190"/><path d="M180 380 C 120 330, 90 290, 130 270"/>
    <path d="M1070 130 C 1110 200, 1130 250, 1090 320"/><path d="M980 120 C 1040 70, 1100 90, 1130 150"/>
  </svg>
  <i class="spark" style="left:5%;top:150px;--t:3.2s"></i><i class="spark" style="left:16%;top:90px;--t:4s;--s:-1s"></i>
  <i class="spark" style="left:3%;top:410px;--t:3.6s;--s:-2s"></i><i class="spark" style="left:24%;top:290px;--t:5s;--s:-.5s"></i>
  <i class="spark" style="right:6%;top:300px;--t:3.4s;--s:-1.5s"></i><i class="spark" style="right:17%;top:90px;--t:4.2s;--s:-2.5s"></i>
  <i class="spark" style="right:3%;top:210px;--t:3s"></i><i class="spark" style="right:26%;top:330px;--t:4.6s;--s:-1s"></i>

  <!-- floating illustrations (inline SVG, no image files needed) -->
  <div class="float f-coin1"><svg viewBox="0 0 120 134"><use href="#coin"/></svg></div>
  <div class="float f-doc"><svg viewBox="0 0 160 186">
    <ellipse cx="82" cy="176" rx="52" ry="7" fill="#000" opacity=".28"/>
    <g transform="rotate(-8 80 92)">
      <rect x="26" y="14" width="108" height="146" rx="11" fill="#C9A07C"/>
      <rect x="18" y="8" width="108" height="146" rx="11" fill="url(#paper)"/>
      <path d="M98 8h16a12 12 0 0 1 12 12v16z" fill="#E9C5A2"/><path d="M126 36H110a12 12 0 0 1-12-12V8z" fill="#C9A07C"/>
      <g stroke="#E1BB96" stroke-width="5.5" stroke-linecap="round"><path d="M34 42h50M34 60h72M34 78h72M34 96h46"/></g>
      <rect x="22" y="12" width="40" height="7" rx="3.5" fill="#fff" opacity=".35"/>
      <circle cx="100" cy="120" r="23" fill="#8A5A30"/><circle cx="100" cy="117" r="23" fill="url(#cg)"/><circle cx="100" cy="117" r="17" fill="none" stroke="#fff" stroke-opacity=".35" stroke-width="2"/>
      <path d="M90 118l8 8 15-18" stroke="#FFEED9" stroke-width="6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>
    </g></svg></div>
  <div class="float f-pie"><svg viewBox="0 0 130 120">
    <ellipse cx="66" cy="108" rx="48" ry="8" fill="#000" opacity=".28"/>
    <g transform="translate(62 54)">
      <path d="M38.3 25.7V39.7A50 40 0 0 1 -47 27.7V13.7A50 40 0 0 0 38.3 25.7Z" fill="#8A5A30"/>
      <path d="M-4 -34 L-4 -22 A50 40 0 0 0 -47 13.7 L-47 1.7 A50 40 0 0 1 -4 -34Z" fill="#B9A58B" transform="translate(-7 -5)"/>
      <g transform="scale(1 .8)">
        <path d="M0 0L0 -50A50 50 0 0 1 38.3 32.1Z" fill="url(#pA)"/>
        <path d="M0 0L38.3 32.1A50 50 0 0 1 -47 17.1Z" fill="url(#pB)"/>
        <path d="M0 0L-47 17.1A50 50 0 0 1 0 -50Z" fill="url(#pC)" transform="translate(-8 -6)"/>
      </g>
      <ellipse cx="-14" cy="-24" rx="22" ry="7" fill="#fff" opacity=".22" transform="rotate(-18 -14 -24)"/>
    </g></svg></div>
  <div class="float f-house"><svg viewBox="0 0 160 150">
    <ellipse cx="82" cy="138" rx="58" ry="8" fill="#000" opacity=".28"/>
    <path d="M110 22h14v30h-14z" fill="#8A5A30"/>
    <path d="M30 66H102V128H30Z" fill="url(#wallL)"/><path d="M102 66L138 52V114L102 128Z" fill="url(#wallR)"/>
    <path d="M14 68L66 18L118 68Z" fill="url(#roofL)"/><path d="M118 68L138 54L86 6L66 18Z" fill="url(#roofR)"/>
    <path d="M14 68L66 18" stroke="#FFEED9" stroke-opacity=".5" stroke-width="2" fill="none"/>
    <rect x="42" y="84" width="26" height="44" rx="2" fill="#1A4C59"/><circle cx="62" cy="108" r="2" fill="#E9C5A2"/>
    <rect x="78" y="84" width="16" height="18" fill="#FFEED9"/><path d="M86 84v18M78 93h16" stroke="#C18652" stroke-width="2"/>
    <path d="M112 84l16-6v16l-16 6z" fill="#FFEED9" opacity=".9"/>
    <circle cx="66" cy="44" r="7" fill="#FFEED9"/><path d="M66 38v12M60 44h12" stroke="#C18652" stroke-width="2"/></svg></div>
  <div class="float f-coin2"><svg viewBox="0 0 120 134"><use href="#coin"/></svg></div>
  <div class="float f-card"><svg viewBox="0 0 176 120">
    <ellipse cx="90" cy="112" rx="68" ry="6" fill="#000" opacity=".25"/>
    <rect x="4" y="4" width="168" height="104" rx="13" fill="url(#cardG)" stroke="#E9C5A2" stroke-opacity=".5" stroke-width="1.5"/>
    <rect x="4" y="18" width="168" height="20" fill="#C18652"/>
    <rect x="18" y="50" width="28" height="21" rx="4" fill="url(#cg)"/><path d="M18 60.5h28M32 50v21" stroke="#8A5A30" stroke-width="1.2"/>
    <text x="18" y="92" font-family="monospace" font-size="11" fill="#FFEED9" letter-spacing=".4">1234 5678 9012 3456</text>
    <circle cx="142" cy="90" r="8" fill="#C18652"/><circle cx="152" cy="90" r="8" fill="#E9C5A2" opacity=".9"/>
    <path d="M10 8 L100 8 L60 100 L10 100Z" fill="#fff" opacity=".07"/></svg></div>
  <div class="float f-growth"><svg viewBox="0 0 110 100">
    <ellipse cx="55" cy="94" rx="44" ry="5" fill="#000" opacity=".25"/>
    <rect x="10" y="60" width="18" height="30" rx="4" fill="url(#pB)"/><rect x="36" y="44" width="18" height="46" rx="4" fill="url(#pA)"/><rect x="62" y="28" width="18" height="62" rx="4" fill="url(#pB)"/>
    <path d="M10 46L40 28L62 36L98 8" stroke="#FFEED9" stroke-width="4.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/><path d="M84 8h14v14" stroke="#FFEED9" stroke-width="4.5" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg></div>

  <svg width="0" height="0" style="position:absolute" aria-hidden="true"><defs>
    <radialGradient id="cg" cx="32%" cy="26%" r="85%"><stop offset="0" stop-color="#FFF6E8"/><stop offset=".45" stop-color="#E9C5A2"/><stop offset="1" stop-color="#C18652"/></radialGradient>
    <linearGradient id="paper" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFF6E8"/><stop offset="1" stop-color="#F0D5B4"/></linearGradient>
    <linearGradient id="pA" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#D9A06B"/><stop offset="1" stop-color="#A8703F"/></linearGradient>
    <linearGradient id="pB" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F1D6B7"/><stop offset="1" stop-color="#D3A97D"/></linearGradient>
    <linearGradient id="pC" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFF6E8"/><stop offset="1" stop-color="#E9C5A2"/></linearGradient>
    <linearGradient id="wallL" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#FFEED9"/><stop offset="1" stop-color="#E9C5A2"/></linearGradient>
    <linearGradient id="wallR" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#D2AC86"/><stop offset="1" stop-color="#B58C66"/></linearGradient>
    <linearGradient id="roofL" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#D9A06B"/><stop offset="1" stop-color="#B7773F"/></linearGradient>
    <linearGradient id="roofR" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#B7773F"/><stop offset="1" stop-color="#8E5A2E"/></linearGradient>
    <linearGradient id="cardG" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#2A6070"/><stop offset="1" stop-color="#12404B"/></linearGradient>
    <g id="coin">
      <ellipse cx="60" cy="124" rx="38" ry="5" fill="#000" opacity=".28"/>
      <circle cx="60" cy="70" r="54" fill="#7A4D26"/><circle cx="60" cy="66" r="54" fill="#9A6535"/>
      <circle cx="60" cy="61" r="54" fill="url(#cg)"/>
      <circle cx="60" cy="61" r="49" fill="none" stroke="#B07A45" stroke-width="3" stroke-dasharray="2.2 3.2" opacity=".8"/>
      <circle cx="60" cy="61" r="41" fill="#E3B98E" opacity=".55"/><circle cx="60" cy="61" r="41" fill="none" stroke="#B07A45" stroke-width="2.5"/>
      <path d="M44 42H80M44 54H80M44 42H59C77 42 77 68 59 68H44L71 96" fill="none" stroke="#FFF6E8" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round" transform="translate(-1.4 -1.4)" opacity=".8"/>
      <path d="M44 42H80M44 54H80M44 42H59C77 42 77 68 59 68H44L71 96" fill="none" stroke="#8A5A30" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
      <ellipse cx="38" cy="26" rx="22" ry="8" fill="#fff" opacity=".35" transform="rotate(-28 38 26)"/>
    </g>
  </defs></svg>

  <section class="hero">
    <span class="pill">AI POWERED</span>
    <h2>Loan Approval Prediction</h2>
    <p class="sub">Get instant prediction on your loan eligibility using<br><em>Decision Tree</em> Machine Learning Model.</p>
    <div class="chips">
      <span><svg class="ic"><use href="#i-shield"/></svg>Accurate Prediction</span>
      <span><svg class="ic"><use href="#i-bolt"/></svg>Instant Results</span>
      <span><svg class="ic"><use href="#i-lock"/></svg>Secure &amp; Private</span>
    </div>
  </section>

  <main class="layout">
    <form class="card-form" id="form" novalidate autocomplete="off">
      <section class="sec" data-sec="1"><h3><svg class="ic"><use href="#i-user"/></svg>1. Personal Information</h3><div class="grid"></div></section>
      <section class="sec" data-sec="2"><h3><svg class="ic"><use href="#i-brief"/></svg>2. Employment &amp; Financial Information</h3><div class="grid"></div></section>
      <section class="sec" data-sec="3"><h3><svg class="ic"><use href="#i-card"/></svg>3. Credit History &amp; Loan Details</h3><div class="grid"></div></section>
      <div class="actions">
        <button type="button" class="btn btn-reset" id="reset"><svg class="ic"><use href="#i-reset"/></svg>Reset</button>
        <button type="submit" class="btn btn-go" id="go"><svg class="ic"><use href="#i-rocket"/></svg><span>Predict Loan Status</span></button>
      </div>
      <p class="safe"><svg class="ic"><use href="#i-shield"/></svg>Your inputs are processed in memory and are not stored by this app.</p>
    </form>

    <aside class="side">
      <section class="panel" id="result" aria-live="polite">
        <h3><svg class="ic"><use href="#i-chart"/></svg>Prediction Result</h3>
        <div class="result-box" id="rbox">
          <div class="r-icon"><svg class="ic"><use href="#i-glass"/></svg></div>
          <div><div class="r-title" style="font-size:20px;font-weight:500">Your prediction will appear here.</div>
          <div class="r-text">Fill in the form and press <b>Predict Loan Status</b>.</div></div>
        </div>
        <div class="conf" id="conf">
          <div class="row"><span>Model Confidence
            <span class="tip" tabindex="0" id="conf-tip" data-tip=""><svg class="ic"><use href="#i-info"/></svg></span></span><b id="conf-val">--</b></div>
          <div class="bar"><i id="conf-bar"></i></div>
          <small id="conf-sub"></small>
        </div>
        <div class="warns" id="warns"></div>
        <div class="errbox" id="errbox"></div>
        <div class="note"><svg class="ic"><use href="#i-info"/></svg><span>This prediction is based on the provided information and may not be 100% accurate. It is not a guarantee of real-world loan approval.</span></div>
        <details class="path" id="path"><summary>How the tree decided</summary><ol id="path-list"></ol><div class="foot" id="path-foot"></div></details>
        <button type="button" class="again" id="again">Start over</button>
      </section>

      <section class="panel">
        <h3><svg class="ic"><use href="#i-tree"/></svg>How It Works</h3>
        <div class="how">
          <p>Our Decision Tree model analyzes <span id="nfeat">13</span> key factors including income, credit score, loan amount, and credit history to predict loan approval. Your answers are followed down a series of yes/no questions until the tree reaches a decision.</p>
          <svg class="tree" viewBox="0 0 120 120" aria-label="Decision tree illustration">
            <g stroke="#E9C5A2" stroke-width="2" fill="none" stroke-linecap="round"><path d="M60 16V30M60 30H28V44M60 30H92V44M28 58V70M28 70H14V82M28 70H42V82M92 58V70M92 70H78V82M92 70H106V82"/></g>
            <rect x="50" y="6" width="20" height="14" rx="4" fill="#E9C5A2"/>
            <rect x="18" y="42" width="20" height="14" rx="4" fill="#C18652"/><rect x="82" y="42" width="20" height="14" rx="4" fill="#C18652"/>
            <rect x="6" y="82" width="16" height="14" rx="4" fill="#FFEED9"/><rect x="34" y="82" width="16" height="14" rx="4" fill="#E9C5A2"/>
            <rect x="70" y="82" width="16" height="14" rx="4" fill="#E9C5A2"/><rect x="98" y="82" width="16" height="14" rx="4" fill="#C18652"/>
          </svg>
          <div class="imp" id="imp" hidden><h4>What this trained model weighs most (feature importance)</h4><div id="imp-rows"></div><small id="imp-foot"></small></div>
        </div>
      </section>

      <div class="strip">
        <div><svg class="ic"><use href="#i-clip"/></svg><span><b id="s13">13</b><small>Input Features</small></span></div>
        <div><svg class="ic"><use href="#i-tree"/></svg><span><b>Decision Tree</b><small>ML Algorithm</small></span></div>
        <div><svg class="ic"><use href="#i-target"/></svg><span><b>Reliable Predictions</b><small>Direct model output</small></span></div>
        <div><svg class="ic"><use href="#i-shield"/></svg><span><b>Privacy First</b><small>Inputs not stored</small></span></div>
      </div>
    </aside>
  </main>
</div>

<footer>&copy; 2026 LOANWISE AI. All rights reserved.</footer>

<script>
const BOOT = __BOOT__;
const $ = (s, r=document) => r.querySelector(s);
const form = $('#form'), rbox = $('#rbox'), resultPanel = $('#result');
const fields = BOOT.fields, byName = Object.fromEntries(fields.map(f => [f.name, f]));
const ICON = (id) => `<svg class="ic"><use href="#${id}"/></svg>`;
let pctTouched = false;

/* ----- background photo (served by our own server; SVG cityscape stays underneath as fallback) ----- */
(function(){
  const img = new Image();
  img.onload = () => {
    $('#photo').style.backgroundImage = 'url("/bg-photo")';
    $('#stage').classList.add('has-photo');
    requestAnimationFrame(() => $('#photo').classList.add('on'));
  };
  img.src = '/bg-photo';
})();

/* ----- build the form from the model's own feature list ----- */
function buildForm(){
  if (BOOT.model_error){
    const b = $('#banner'); b.textContent = 'Model could not be loaded: ' + BOOT.model_error; b.classList.add('show');
  }
  $('#nfeat').textContent = $('#s13').textContent = BOOT.meta.n_features || fields.length;
  fields.forEach(f => {
    const wrap = document.createElement('div');
    wrap.className = 'field' + (f.name === 'previous_loan_defaults_on_file' ? ' span2' : '');
    wrap.dataset.name = f.name;
    const label = f.label.replace(/ \(([^)]+)\)$/, ' <small>($1)</small>');
    let control;
    if (f.kind === 'select'){
      control = `<select id="${f.name}" name="${f.name}" aria-label="${f.label}">` +
        f.options.map(o => `<option value="${o}">${o}</option>`).join('') + `</select>`;
    } else {
      control = `<input id="${f.name}" name="${f.name}" type="number" inputmode="decimal" step="${f.step}" min="${f.min}" max="${f.max}" placeholder="e.g. ${f.default}" aria-label="${f.label}">`;
    }
    wrap.innerHTML = `<label for="${f.name}"><span class="lt">${label}</span><span class="tip" tabindex="0" data-tip="${f.tip.replace(/"/g,'&quot;')}">${ICON('i-info')}</span></label>${control}<div class="msg"></div>`;
    $(`.sec[data-sec="${f.section}"] .grid`).appendChild(wrap);
  });
}
function setDefaults(){
  fields.forEach(f => { $('#'+f.name).value = f.default; });
  pctTouched = false;
  autoPercent();
}
function clearAll(){
  fields.forEach(f => { const el = $('#'+f.name); el.value = f.kind === 'select' ? f.options[0] : ''; });
  pctTouched = false;
  document.querySelectorAll('.field.err').forEach(x => x.classList.remove('err'));
  resetResult();
  const first = $('#person_age'); if (first) first.focus({preventScroll:true});
}

/* loan % of income: fill automatically until the user types their own value */
function autoPercent(){
  if (pctTouched) return;
  const inc = parseFloat($('#person_income').value), amt = parseFloat($('#loan_amnt').value);
  const p = $('#loan_percent_income');
  if (inc > 0 && amt >= 0) p.value = Math.round(amt / inc * 10000) / 100; else p.value = '';
}

/* ----- validation (mirrors the server) ----- */
function validateField(f){
  const wrap = $(`.field[data-name="${f.name}"]`), el = $('#'+f.name), msg = $('.msg', wrap);
  let err = '';
  const raw = String(el.value).trim();
  if (raw === '') err = 'This field is required.';
  else if (f.kind === 'number'){
    const v = Number(raw);
    if (!Number.isFinite(v)) err = 'Enter a valid number.';
    else if (v < f.min || v > f.max) err = `Must be between ${f.min.toLocaleString()} and ${f.max.toLocaleString()}.`;
    else if (f.integer && !Number.isInteger(v)) err = 'Enter a whole number.';
  }
  wrap.classList.toggle('err', !!err); msg.textContent = err;
  return !err;
}
form.addEventListener('input', e => {
  const name = e.target.name;
  if (name === 'loan_percent_income') pctTouched = e.target.value !== '';
  if (name === 'person_income' || name === 'loan_amnt') autoPercent();
  const f = byName[name]; if (f && $(`.field[data-name="${name}"]`).classList.contains('err')) validateField(f);
});

/* ----- result rendering ----- */
function resetResult(){
  resultPanel.className = 'panel';
  rbox.className = 'result-box';
  rbox.innerHTML = `<div class="r-icon">${ICON('i-glass')}</div><div><div class="r-title" style="font-size:20px;font-weight:500">Your prediction will appear here.</div><div class="r-text">Fill in the form and press <b>Predict Loan Status</b>.</div></div>`;
  ['conf','warns','errbox'].forEach(id => $('#'+id).classList.remove('show'));
  $('#conf-bar').style.width = '0';
  $('#path').classList.remove('show'); $('#path').open = false; $('#again').classList.remove('show');
}
function showError(text){
  const e = $('#errbox'); e.textContent = text; e.classList.add('show');
}
function showResult(r){
  $('#errbox').classList.remove('show');
  const ok = r.approved;
  resultPanel.className = 'panel ' + (ok ? 'state-ok' : 'state-bad');
  rbox.className = 'result-box pop';
  rbox.innerHTML = `<div class="r-icon ${ok ? 'draw' : ''}">${ICON(ok ? 'i-check' : 'i-x')}</div>
    <div><div class="r-title">${r.label}</div>
    <div class="r-text">${ok
      ? 'Based on the details you entered, the model predicts this application would be approved.'
      : 'Based on the details you entered, the model predicts this application would not be approved.'}</div></div>`;
  if (r.probability){
    const pc = r.probability.predicted * 100;
    $('#conf-val').textContent = pc.toFixed(2) + '%';
    $('#conf-sub').textContent = `Approval probability ${(r.probability.approved*100).toFixed(2)}% | Rejection probability ${(r.probability.rejected*100).toFixed(2)}%`;
    $('#conf-tip').dataset.tip = 'The share of training examples in the tree leaf that matches your inputs and share the predicted outcome. A fully grown tree often gives 100%. It is not a calibrated real-world probability.';
    $('#conf').classList.add('show');
    requestAnimationFrame(() => requestAnimationFrame(() => { $('#conf-bar').style.width = pc + '%'; }));
  } else $('#conf').classList.remove('show');
  const w = $('#warns');
  if (r.warnings && r.warnings.length){ w.innerHTML = '<ul>' + r.warnings.map(x => `<li>${x}</li>`).join('') + '</ul>'; w.classList.add('show'); }
  else w.classList.remove('show');
  if (r.path){
    $('#path-list').innerHTML = r.path.steps.map(s => `<li><b>${s.label}</b> = ${s.value} <span style="opacity:.8">(${s.rule})</span></li>`).join('');
    $('#path-foot').textContent = `${r.path.total} yes/no questions were asked. The final leaf is based on ${r.path.leaf_samples.toLocaleString()} training sample(s).`;
    $('#path').classList.add('show');
  }
  $('#again').classList.add('show');
  if (window.matchMedia('(max-width:1100px)').matches) resultPanel.scrollIntoView({behavior:'smooth', block:'start'});
}

/* ----- submit ----- */
form.addEventListener('submit', async e => {
  e.preventDefault();
  const valid = fields.map(validateField).every(Boolean);
  if (!valid){
    showError('Please fix the highlighted fields and try again.');
    const bad = $('.field.err input, .field.err select'); if (bad) bad.focus();
    return;
  }
  const payload = {}; fields.forEach(f => payload[f.name] = $('#'+f.name).value);
  const btn = $('#go'), label = $('span', btn);
  btn.disabled = true; label.textContent = 'Analyzing...'; btn.insertAdjacentHTML('afterbegin', '<i class="spin"></i>');
  resultPanel.classList.add('loading');
  const started = Date.now();
  try{
    const res = await fetch('/predict', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(payload)});
    const data = await res.json().catch(() => ({}));
    await new Promise(r => setTimeout(r, Math.max(0, 450 - (Date.now() - started))));
    resultPanel.classList.remove('loading');
    if (!res.ok || !data.ok){
      if (data.errors) Object.entries(data.errors).forEach(([n, m]) => { const w = $(`.field[data-name="${n}"]`); if (w){ w.classList.add('err'); $('.msg', w).textContent = m; } });
      resetResult(); showError(data.message || 'Prediction failed. Please try again.');
    } else showResult(data);
  } catch(err){
    resultPanel.classList.remove('loading');
    showError('Could not reach the server. Check your connection and try again.');
  } finally {
    btn.disabled = false; label.textContent = 'Predict Loan Status'; const s = $('.spin', btn); if (s) s.remove();
  }
});
$('#reset').addEventListener('click', clearAll);
$('#again').addEventListener('click', () => { clearAll(); window.scrollTo({top: form.offsetTop - 120, behavior:'smooth'}); });

/* ----- feature importance (real values from the trained model) ----- */
function buildImportance(){
  const imp = BOOT.meta.importance; if (!imp) return;
  const top = imp.slice(0, 5), max = top[0].value || 1;
  $('#imp-rows').innerHTML = top.map(t => `<div class="r"><span>${t.label}</span><span class="b"><i style="width:${t.value/max*100}%"></i></span><span>${(t.value*100).toFixed(1)}%</span></div>`).join('');
  $('#imp-foot').textContent = `Top 5 of ${imp.length} features, taken from the model. Tree depth ${BOOT.meta.depth}, ${BOOT.meta.leaves.toLocaleString()} leaves.`;
  $('#imp').hidden = false;
}

/* mouse parallax for the floating illustrations */
(function(){
  const st = $('#stage'); if (!st || matchMedia('(prefers-reduced-motion:reduce)').matches) return;
  st.addEventListener('mousemove', e => {
    const r = st.getBoundingClientRect();
    st.style.setProperty('--px', ((e.clientX - r.left) / r.width - .5).toFixed(3));
    st.style.setProperty('--py', ((e.clientY - r.top) / Math.min(r.height, 900) - .5).toFixed(3));
  });
  st.addEventListener('mouseleave', () => { st.style.setProperty('--px', 0); st.style.setProperty('--py', 0); });
})();

buildForm(); setDefaults(); buildImportance();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False)
