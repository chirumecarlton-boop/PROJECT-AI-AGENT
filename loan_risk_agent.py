# ============================================================================
#  AI LOAN MANAGEMENT & CREDIT RISK AGENT  (single-file Streamlit app)
# ---------------------------------------------------------------------------
#  Capabilities
#    • Ingest data: CSV / Excel / SQLite / built-in synthetic samples / simulated bureau
#    • Data-quality validation (errors, warnings, missing fields)
#    • Fraud & inconsistency detection (identity, income, bureau cross-checks)
#    • Credit metrics: DTI, LTV, DSCR, EAD, PD (scorecard), LGD, ECL
#    • Risk scoring 0-100, grades A-E, risk-based pricing
#    • Decisions: Approve / Approve with Conditions / Manual Review / Reject
#    • Portfolio dashboard: exposure, delinquency buckets, ECL, stress testing
#    • Policy & compliance checks, audit trail, downloadable reports
#
#  Run:   pip install -r requirements.txt
#         streamlit run loan_risk_agent.py
# ============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import json
import random
import hashlib
from datetime import datetime, timedelta

# ---------------------------------------------------------------- page config
st.set_page_config(page_title="CreditRisk AI — Loan & Risk Agent",
                   page_icon="🏦", layout="wide",
                   initial_sidebar_state="expanded")
px.defaults.template = "plotly_white"

APP_VERSION = "1.0.0"

# ============================================================ 1. CONFIG =====
DEFAULT_POLICY = {
    "min_age": 18, "max_age": 75,
    "min_annual_income": 15000.0,
    "min_bureau_score": 580,
    "max_delinq_24m": 2,
    "dti_approve": 0.36, "dti_conditional": 0.43, "dti_hard": 0.50,
    "ltv_approve": 0.80, "ltv_conditional": 0.90, "ltv_hard": 0.95,
    "score_approve": 75.0, "score_conditional": 60.0, "score_manual_floor": 45.0,
    "base_rate": 6.50,
    "fee_factor": 0.02,          # financed fees -> EAD uplift
    "max_loan_to_income": 5.0,
}

SCORE_WEIGHTS = {
    "credit_score": 0.30, "dti": 0.20, "ltv": 0.15,
    "employment": 0.10, "delinquency": 0.10, "history": 0.10, "affordability": 0.05,
}

GRADE_MARGIN = {"A": 1.00, "B": 2.25, "C": 3.75, "D": 5.75, "E": 8.50}
GRADE_LABEL  = {"A": "Low Risk", "B": "Moderate-Low", "C": "Moderate",
                "D": "High", "E": "Very High"}

HAIRCUTS = {"Residential Property": 0.20, "Commercial Property": 0.30,
            "Vehicle": 0.30, "Cash / Fixed Deposit": 0.05, "Securities": 0.15}

DECISION_STYLE = {"Approve": ("#16a34a", "✅"),
                  "Approve with Conditions": ("#d97706", "🟡"),
                  "Manual Review": ("#2563eb", "🔎"),
                  "Reject": ("#dc2626", "⛔")}
DECISION_ORDER = list(DECISION_STYLE.keys())
def go_to_application():
    st.session_state["nav"] = "🧾 New Application"

# PD calibration curve (composite score -> 12-month PD), interpolated
PD_X = [0, 35, 45, 55, 65, 75, 85, 100]
PD_Y = [0.55, 0.30, 0.18, 0.09, 0.04, 0.015, 0.005, 0.002]

PORTFOLIO_PD  = {"Current": 0.010, "1-30 DPD": 0.05, "31-60 DPD": 0.12,
                 "61-90 DPD": 0.28, "90+ DPD": 0.55, "Default": 0.95}
PORTFOLIO_LGD = {"Mortgage": 0.35, "Auto": 0.55, "Personal": 0.85,
                 "Business": 0.65, "Credit Card": 0.90}

BUCKET_COLORS = {"Current": "#16a34a", "1-30 DPD": "#f59e0b", "31-60 DPD": "#f97316",
                 "61-90 DPD": "#ef4444", "90+ DPD": "#b91c1c", "Default": "#7f1d1d"}

PURPOSES = ["Home Purchase", "Home Improvement", "Auto Loan", "Debt Consolidation",
            "Personal Loan", "Small Business", "Education", "Credit Card Refinance"]
COLLATERAL_TYPES = ["None (Unsecured)", "Residential Property", "Commercial Property",
                    "Vehicle", "Cash / Fixed Deposit", "Securities"]
EMPLOYMENT = ["Salaried - Permanent", "Salaried - Contract", "Self-Employed",
              "Retired", "Unemployed"]
TERMS = [12, 24, 36, 48, 60, 84, 120, 180, 240, 360]

REQUIRED_FIELDS = ["applicant_id", "full_name", "age", "annual_income",
                   "employment_status", "loan_amount", "term_months", "purpose"]
APP_FIELDS = ["applicant_id", "full_name", "age", "employment_status", "employer",
              "job_tenure_years", "annual_income", "monthly_debt", "credit_score",
              "delinq_24m", "prior_bankruptcy", "credit_history_years",
              "revolving_utilization", "email", "phone", "loan_amount", "purpose",
              "term_months", "offered_rate", "collateral_type", "collateral_value",
              "down_payment"]

FIRST = ["James","Mary","Robert","Patricia","John","Jennifer","Michael","Linda",
         "David","Elizabeth","William","Barbara","Richard","Susan","Joseph","Jessica",
         "Thomas","Sarah","Charles","Karen","Daniel","Nancy","Matthew","Lisa",
         "Anthony","Mark","Steven","Emily","Andrew","Paul","Joshua","Kenneth"]
LAST = ["Smith","Johnson","Williams","Brown","Jones","Garcia","Miller","Davis",
        "Martinez","Wilson","Anderson","Taylor","Moore","Jackson","Lee","Thompson",
        "White","Harris","Clark","Lewis","Walker","Hall","Young","King","Wright",
        "Scott","Torres","Nguyen","Hill","Flores","Green","Adams"]
EMPLOYERS = ["Acme Corp", "Globex", "Initech", "Umbrella Health", "Stark Industries",
             "Wayne Enterprises", "Hooli", "Pied Piper", "Vandelay Industries", "Soylent Corp"]

# ==================================================== 2. SMALL HELPERS ======
def fnum(v, default=None):
    """Robust float coercion; returns `default` for NaN/None/bad values."""
    try:
        if v is None:
            return default
        f = float(v)
        if np.isnan(f):
            return default
        return f
    except (TypeError, ValueError):
        return default

def clip(x, lo=0.0, hi=100.0):
    return float(max(lo, min(hi, x)))

def is_blank(v):
    if v is None:
        return True
    try:
        if isinstance(v, float) and np.isnan(v):
            return True
    except Exception:
        pass
    return isinstance(v, str) and v.strip() == ""

def fmt_pct(x, digits=1):
    return "—" if x is None else f"{x * 100:.{digits}f}%"

def fmt_money(x):
    return "—" if x is None else f"${x:,.0f}"

def dpd_status(dpd):
    dpd = fnum(dpd, 0) or 0
    if dpd <= 0:  return "Current"
    if dpd <= 30: return "1-30 DPD"
    if dpd <= 60: return "31-60 DPD"
    if dpd <= 90: return "61-90 DPD"
    if dpd <= 120: return "90+ DPD"
    return "Default"

# ================================================= 3. FINANCIAL MATH ========
def monthly_payment(principal, annual_rate_pct, term_months):
    p = fnum(principal, 0.0) or 0.0
    n = int(fnum(term_months, 0) or 0)
    r = (fnum(annual_rate_pct, 0.0) or 0.0) / 100.0 / 12.0
    if p <= 0 or n <= 0:
        return 0.0
    if r == 0:
        return p / n
    return p * r * (1 + r) ** n / ((1 + r) ** n - 1)

def compute_metrics(app, rate_pct, policy):
    """Payment, DTI, DSCR, residual income, LTV, EAD for a given rate."""
    income = fnum(app.get("annual_income"), 0.0) or 0.0
    monthly_income = income / 12.0
    monthly_debt = fnum(app.get("monthly_debt"), 0.0) or 0.0
    loan = fnum(app.get("loan_amount"), 0.0) or 0.0
    term = int(fnum(app.get("term_months"), 0) or 0)
    payment = monthly_payment(loan, rate_pct, term)
    obligations = monthly_debt + payment
    dti = obligations / monthly_income if monthly_income > 0 else None
    dscr = monthly_income / obligations if obligations > 0 else None
    residual = monthly_income - obligations
    cval = fnum(app.get("collateral_value"), 0.0) or 0.0
    ctype = app.get("collateral_type")
    secured = ctype not in (None, "", "None (Unsecured)") and cval > 0
    ltv = loan / cval if secured and cval > 0 else None
    lti = loan / income if income > 0 else None
    ead = loan * (1 + policy.get("fee_factor", 0.02))       # EAD ≈ principal + financed fees
    return {"payment": payment, "dti": dti, "dscr": dscr, "residual": residual,
            "ltv": ltv, "secured": secured, "loan_to_income": lti, "ead": ead}

# ==================================================== 4. SCORECARD ==========
def _sub_credit(cs):
    return clip((cs - 300) / 550 * 100)

def _sub_dti(dti):
    return None if dti is None else clip(100 - (dti - 0.10) / 0.40 * 100)

def _sub_ltv(ltv, secured):
    if secured and ltv is not None:
        return clip(100 - (ltv - 0.30) / 0.70 * 100)
    return 45.0                                  # unsecured -> neutral-slight penalty

def _sub_employment(status, tenure):
    base = {"Salaried - Permanent": 78, "Salaried - Contract": 58,
            "Self-Employed": 65, "Retired": 60, "Unemployed": 8}.get(status, 45)
    return clip(base + min(fnum(tenure, 0) or 0, 12) * 1.8)

def _sub_delinq(delinq, bankruptcy):
    bk = bankruptcy in (True, "True", "Yes", 1, "1")
    return clip(100 - 28 * (fnum(delinq, 0) or 0) - (55 if bk else 0))

def _sub_history(hist_years, util):
    h = fnum(hist_years, 0) or 0
    base = 35 if h < 2 else 60 if h < 5 else 85 if h < 10 else 95
    u = fnum(util, 0) or 0
    pen = 25 if u > 0.8 else 12 if u > 0.5 else 5 if u > 0.3 else 0
    return clip(base - pen)

def _sub_afford(lti):
    return 50.0 if lti is None else clip(100 - (lti - 0.5) / 3.5 * 100)

def score_applicant(app, policy, credit_score, dti, lti, secured, ltv):
    comp = {"credit_score": _sub_credit(credit_score) if credit_score else None,
            "dti": _sub_dti(dti),
            "ltv": _sub_ltv(ltv, secured),
            "employment": _sub_employment(app.get("employment_status"),
                                          app.get("job_tenure_years")),
            "delinquency": _sub_delinq(app.get("delinq_24m"), app.get("prior_bankruptcy")),
            "history": _sub_history(app.get("credit_history_years"),
                                    app.get("revolving_utilization")),
            "affordability": _sub_afford(lti)}
    num = den = 0.0
    missing = []
    for k, w in SCORE_WEIGHTS.items():
        v = comp.get(k)
        if v is None:
            missing.append(k)
            continue
        num += v * w
        den += w
    score = round(num / den, 1) if den > 0 else 0.0
    return score, comp, missing

def grade_of(score):
    if score >= 85: return "A"
    if score >= 75: return "B"
    if score >= 65: return "C"
    if score >= 50: return "D"
    return "E"

def compute_pd(score):
    return float(np.interp(score, PD_X, PD_Y))

def compute_lgd(ead, ctype, cval):
    """LGD = 1 - expected recovery; floored at 5%, unsecured baseline 85%."""
    if ctype in (None, "", "None (Unsecured)") or not cval or cval <= 0 or ead <= 0:
        return 0.85
    haircut = HAIRCUTS.get(ctype, 0.35)
    recovery = (cval * (1 - haircut)) / ead
    return float(clip(1 - recovery, 0.05, 1.0))

def grade_rate(grade, policy):
    return round(policy.get("base_rate", 6.5) + GRADE_MARGIN[grade], 2)

# ==================================================== 5. VALIDATION =========
def validate_application(app, policy):
    errors, warnings, missing = [], [], []
    for f in REQUIRED_FIELDS:
        if is_blank(app.get(f)):
            missing.append(f)

    age = fnum(app.get("age"))
    if age is not None and not (policy["min_age"] <= age <= policy["max_age"]):
        errors.append(f"Age {age:.0f} outside allowed range "
                      f"{policy['min_age']}-{policy['max_age']}.")

    income = fnum(app.get("annual_income"))
    if income is not None and income <= 0:
        errors.append("Annual income must be greater than zero.")
    elif income is not None and income < policy["min_annual_income"]:
        warnings.append(f"Annual income {income:,.0f} below policy minimum "
                        f"{policy['min_annual_income']:,.0f}.")

    loan = fnum(app.get("loan_amount"))
    if loan is not None and loan <= 0:
        errors.append("Loan amount must be greater than zero.")
    if income and loan and loan / income > policy["max_loan_to_income"]:
        warnings.append(f"Loan is {loan / income:.1f}x annual income "
                        f"(policy max {policy['max_loan_to_income']:.0f}x).")

    term = int(fnum(app.get("term_months"), 0) or 0)
    if term and term not in TERMS:
        warnings.append(f"Term {term}m is non-standard "
                        f"(allowed: {', '.join(map(str, TERMS))}).")

    ctype, cval = app.get("collateral_type"), fnum(app.get("collateral_value"))
    secured_purposes = {"Home Purchase", "Commercial Property Purchase"}
    if ctype in (None, "", "None (Unsecured)") or (cval or 0) <= 0:
        if app.get("purpose") in secured_purposes:
            errors.append("Secured purpose requires a collateral type and value.")
        else:
            warnings.append("No collateral provided — treated as unsecured (higher LGD).")

    if is_blank(app.get("email")):
        warnings.append("Email missing — e-consent cannot be captured.")
    return {"errors": errors, "warnings": warnings, "missing": missing}

# ==================================================== 6. FRAUD ==============
DISPOSABLE = ("mailinator.com", "tempmail.com", "10minutemail.com",
              "guerrillamail.com", "yopmail.com", "trashmail.com", "fakeinbox.com")

def detect_fraud(app, bureau, all_apps):
    flags = []
    def add(check, severity, detail):
        flags.append({"check": check, "severity": severity, "detail": detail})

    income = fnum(app.get("annual_income"))
    age = fnum(app.get("age"))
    email = str(app.get("email") or "").lower().strip()
    phone = str(app.get("phone") or "").strip()

    if age is not None and (age < 18 or age > 100):
        add("Invalid applicant age", "High",
            f"Reported age {age:.0f} is implausible / violates policy.")
    if email and any(d in email for d in DISPOSABLE):
        add("Disposable email domain", "High",
            f"'{email}' uses a known temporary-email provider.")
    if income and income >= 100000 and income % 10000 == 0:
        add("Round-number income", "Low",
            "Stated income is a large round number; verify with documents.")

    if bureau:
        b_inc = fnum(bureau.get("bureau_annual_income"))
        if income and b_inc and b_inc > 0:
            dev = abs(income - b_inc) / b_inc
            if dev > 0.50:
                add("Income mismatch vs bureau", "High",
                    f"Stated {income:,.0f} vs bureau {b_inc:,.0f} ({dev * 100:.0f}% deviation).")
            elif dev > 0.25:
                add("Income variance vs bureau", "Medium",
                    f"Stated {income:,.0f} vs bureau {b_inc:,.0f} ({dev * 100:.0f}% deviation).")
        a_cs, b_cs = fnum(app.get("credit_score")), fnum(bureau.get("credit_score"))
        if a_cs and b_cs and abs(a_cs - b_cs) > 60:
            add("Credit score inconsistency", "Medium",
                f"Application {a_cs:.0f} vs bureau {b_cs:.0f}.")
        inq = fnum(bureau.get("hard_inquiries_6m"), 0) or 0
        if inq >= 6:
            add("Credit-seeking spike", "Medium",
                f"{inq:.0f} hard inquiries in the last 6 months.")

    if all_apps is not None and len(all_apps) > 0:
        aid = str(app.get("applicant_id"))
        try:
            if phone and "phone" in all_apps.columns:
                dups = all_apps[(all_apps["phone"].astype(str).str.strip() == phone)
                                & (all_apps["applicant_id"].astype(str) != aid)]
                if len(dups) > 0:
                    add("Duplicate phone number", "High",
                        "Phone also used by: "
                        + ", ".join(dups["applicant_id"].astype(str).head(3)) + ".")
            if email and "email" in all_apps.columns:
                dups = all_apps[(all_apps["email"].astype(str).str.lower().str.strip() == email)
                                & (all_apps["applicant_id"].astype(str) != aid)]
                if len(dups) > 0:
                    add("Duplicate email address", "Medium",
                        "Email also used by: "
                        + ", ".join(dups["applicant_id"].astype(str).head(3)) + ".")
        except Exception:
            pass
    return flags

# ==================================================== 7. POLICY CHECKS ======
def policy_checks(app, policy, cs, dti, ltv, secured, validation):
    rows = []
    def add(name, ok, detail, warn_only=False):
        rows.append({"Policy Check": name,
                     "Status": "Pass" if ok else ("Warning" if warn_only else "Fail"),
                     "Detail": detail})
    age, income = fnum(app.get("age")), fnum(app.get("annual_income"))
    add(f"Applicant age {policy['min_age']}-{policy['max_age']}",
        age is not None and policy["min_age"] <= age <= policy["max_age"],
        f"Age: {'—' if age is None else f'{age:.0f}'}")
    add(f"Minimum income ≥ {policy['min_annual_income']:,.0f}",
        income is not None and income >= policy["min_annual_income"],
        "Income missing" if income is None else f"Income: {income:,.0f}", warn_only=True)
    add(f"Bureau score ≥ {policy['min_bureau_score']}",
        cs is not None and cs >= policy["min_bureau_score"],
        "No score on file" if cs is None else f"Score: {cs:.0f}")
    if dti is not None:
        add(f"DTI ≤ {policy['dti_approve'] * 100:.0f}% (approve) / "
            f"≤ {policy['dti_conditional'] * 100:.0f}% (conditional)",
            dti <= policy["dti_conditional"], f"DTI: {fmt_pct(dti)}")
    else:
        add("DTI computable", False, "Income/debt data missing")
    if secured and ltv is not None:
        add(f"LTV ≤ {policy['ltv_approve'] * 100:.0f}% (approve) / "
            f"≤ {policy['ltv_conditional'] * 100:.0f}% (conditional)",
            ltv <= policy["ltv_conditional"], f"LTV: {fmt_pct(ltv)}")
    bk = app.get("prior_bankruptcy") in (True, "True", "Yes", 1, "1")
    add("No prior bankruptcy", not bk, "Bankruptcy flagged" if bk else "None reported")
    d = fnum(app.get("delinq_24m"), 0) or 0
    add(f"Delinquencies ≤ {policy['max_delinq_24m']} in 24m",
        d <= policy["max_delinq_24m"], f"{d:.0f} delinquency event(s)", warn_only=True)
    add("Required fields complete",
        not validation["errors"] and not validation["missing"],
        "See Data Quality tab for details")
    return pd.DataFrame(rows)

# ==================================================== 8. DECISION ===========
def make_decision(app, policy, score, grade, dti, ltv, secured, fraud,
                  validation, credit_available, rate):
    reasons, conditions = [], []
    high = [f for f in fraud if f["severity"] == "High"]
    med = [f for f in fraud if f["severity"] == "Medium"]
    bk = app.get("prior_bankruptcy") in (True, "True", "Yes", 1, "1")
    cs = fnum(app.get("credit_score"))

    # ---------- hard stops -> REJECT ----------
    for f in high:
        reasons.append(f"REJECT — suspected fraud: {f['check']} ({f['detail']})")
    if bk:
        reasons.append("REJECT — prior bankruptcy on record (policy: automatic decline).")
    if app.get("employment_status") == "Unemployed":
        reasons.append("REJECT — no verifiable employment income; repayment capacity "
                       "cannot be established.")
    if dti is not None and dti > policy["dti_hard"]:
        reasons.append(f"REJECT — DTI {fmt_pct(dti)} exceeds hard cap "
                       f"{policy['dti_hard'] * 100:.0f}%.")
    if secured and ltv is not None and ltv > policy["ltv_hard"]:
        reasons.append(f"REJECT — LTV {fmt_pct(ltv)} exceeds hard cap "
                       f"{policy['ltv_hard'] * 100:.0f}%.")
    if cs is not None and cs < policy["min_bureau_score"]:
        reasons.append(f"REJECT — credit score {cs:.0f} below minimum "
                       f"{policy['min_bureau_score']}.")
    if score < policy["score_manual_floor"]:
        reasons.append(f"REJECT — composite score {score:.1f} below manual-review floor "
                       f"{policy['score_manual_floor']:.0f}.")
    if reasons:
        return "Reject", reasons, conditions

    # ---------- data problems -> MANUAL REVIEW ----------
    if validation["errors"] or validation["missing"]:
        for e in validation["errors"]:
            reasons.append(f"MANUAL REVIEW — data issue: {e}")
        if validation["missing"]:
            reasons.append("MANUAL REVIEW — missing required fields: "
                           + ", ".join(validation["missing"]) + ".")
        return "Manual Review", reasons, conditions
    if not credit_available:
        reasons.append("MANUAL REVIEW — no verifiable credit score; "
                       "order a bureau report before deciding.")
        return "Manual Review", reasons, conditions
    if med:
        for f in med:
            reasons.append(f"MANUAL REVIEW — verification needed: {f['check']} ({f['detail']})")
        return "Manual Review", reasons, conditions

    # ---------- clean APPROVE ----------
    dti_a = dti is not None and dti <= policy["dti_approve"]
    ltv_a = (not secured) or (ltv is not None and ltv <= policy["ltv_approve"])
    if score >= policy["score_approve"] and dti_a and ltv_a and not validation["warnings"]:
        reasons.append(f"APPROVE — strong composite score {score:.1f} (grade {grade}).")
        if dti_a:
            reasons.append(f"APPROVE — DTI {fmt_pct(dti)} within "
                           f"{policy['dti_approve'] * 100:.0f}% threshold.")
        if secured:
            reasons.append(f"APPROVE — LTV {fmt_pct(ltv)} within "
                           f"{policy['ltv_approve'] * 100:.0f}% threshold.")
        return "Approve", reasons, conditions

    # ---------- APPROVE WITH CONDITIONS ----------
    dti_c = dti is not None and dti <= policy["dti_conditional"]
    ltv_c = (not secured) or (ltv is not None and ltv <= policy["ltv_conditional"])
    if score >= policy["score_conditional"] and dti_c and ltv_c:
        reasons.append(f"CONDITIONAL — composite score {score:.1f} (grade {grade}) "
                       f"meets the conditional band.")
        if dti is not None and dti > policy["dti_approve"]:
            conditions.append(f"Elevated DTI ({fmt_pct(dti)}): obtain proof of income "
                              "(2 recent payslips / tax returns) and enrol in autopay.")
        if secured and ltv is not None and ltv > policy["ltv_approve"]:
            max_loan = (fnum(app.get("collateral_value"), 0) or 0) * policy["ltv_approve"]
            conditions.append(f"LTV {fmt_pct(ltv)} > {policy['ltv_approve'] * 100:.0f}%: "
                              f"reduce loan to ≤ {max_loan:,.0f} or pledge additional collateral.")
        if score < policy["score_approve"]:
            conditions.append(f"Risk-based pricing applied at {rate:.2f}% for grade {grade}; "
                              "a co-borrower would improve terms.")
        if validation["warnings"]:
            conditions.append("Resolve data warnings: " + "; ".join(validation["warnings"][:2]))
        conditions.append(f"Pricing set at {rate:.2f}% per grade-{grade} risk-based policy; "
                          "first-payment verification call required.")
        return "Approve with Conditions", reasons, conditions

    # ---------- fallback MANUAL REVIEW ----------
    if dti is None:
        reasons.append("MANUAL REVIEW — DTI cannot be computed (income/debt data missing).")
    if dti is not None and dti > policy["dti_conditional"]:
        reasons.append(f"MANUAL REVIEW — DTI {fmt_pct(dti)} above conditional cap "
                       f"{policy['dti_conditional'] * 100:.0f}%.")
    if secured and ltv is not None and ltv > policy["ltv_conditional"]:
        reasons.append(f"MANUAL REVIEW — LTV {fmt_pct(ltv)} above conditional cap.")
    if score < policy["score_approve"]:
        reasons.append(f"MANUAL REVIEW — score {score:.1f} sits in the review band "
                       f"({policy['score_conditional']:.0f}-{policy['score_approve']:.0f}).")
    if not reasons:
        reasons.append("MANUAL REVIEW — application falls between policy bands; "
                       "underwriter review required.")
    return "Manual Review", reasons, conditions

def build_explanation(app, res):
    strengths, concerns = [], []
    cs = res["credit_score"]
    if cs is not None:
        if cs >= 740:  strengths.append(f"Excellent bureau score ({cs:.0f}) — strong repayment history.")
        elif cs >= 700: strengths.append(f"Good bureau score ({cs:.0f}).")
        elif cs >= 640: concerns.append(f"Fair bureau score ({cs:.0f}) — sub-prime pricing applies.")
        else: concerns.append(f"Low bureau score ({cs:.0f}) — elevated default probability.")
    dti = res["dti"]
    if dti is not None:
        if dti <= 0.36:  strengths.append(f"Healthy DTI ({fmt_pct(dti)}) — comfortable repayment capacity.")
        elif dti <= 0.43: concerns.append(f"Elevated DTI ({fmt_pct(dti)}) — thin income cushion.")
        else: concerns.append(f"Excessive DTI ({fmt_pct(dti)}) — repayment capacity is strained.")
    if res["secured"]:
        ltv = res["ltv"]
        if ltv is not None:
            if ltv <= 0.8: strengths.append(f"Conservative LTV ({fmt_pct(ltv)}) — solid collateral protection.")
            else: concerns.append(f"High LTV ({fmt_pct(ltv)}) — thin equity cushion in a downturn.")
    else:
        concerns.append("Unsecured exposure — recovery in default relies solely on the borrower.")
    tenure = fnum(app.get("job_tenure_years"), 0) or 0
    if tenure >= 5:
        strengths.append(f"Stable employment ({tenure:.0f} years in current job).")
    delinq = fnum(app.get("delinq_24m"), 0) or 0
    if delinq > 0:
        concerns.append(f"{delinq:.0f} delinquency event(s) in the last 24 months.")
    if (fnum(app.get("credit_history_years"), 0) or 0) < 2:
        concerns.append("Thin credit file (history under 2 years).")
    return strengths, concerns

# ==================================================== 9. PIPELINE ===========
def run_assessment(app, policy=None, bureau=None, all_apps=None, log_audit=True):
    policy = policy or st.session_state.get("policy", DEFAULT_POLICY)
    validation = validate_application(app, policy)
    fraud = detect_fraud(app, bureau, all_apps)

    offered_rate = fnum(app.get("offered_rate"), 10.0) or 10.0
    m0 = compute_metrics(app, offered_rate, policy)          # provisional pass

    cs = fnum(app.get("credit_score"))
    if cs is None and bureau:
        cs = fnum(bureau.get("credit_score"))
    income = fnum(app.get("annual_income"), 0.0) or 0.0
    loan = fnum(app.get("loan_amount"), 0.0) or 0.0
    lti = loan / income if income > 0 else None

    score, comp, missing_comp = score_applicant(app, policy, cs, m0["dti"], lti,
                                                m0["secured"], m0["ltv"])
    grade = grade_of(score)
    pd_v = compute_pd(score)
    rate = grade_rate(grade, policy)
    m1 = compute_metrics(app, rate, policy)                  # priced pass
    dti, ltv, ead = m1["dti"], m1["ltv"], m1["ead"]
    lgd = compute_lgd(ead, app.get("collateral_type"), fnum(app.get("collateral_value"), 0) or 0)
    ecl = pd_v * lgd * ead

    decision, reasons, conditions = make_decision(
        app, policy, score, grade, dti, ltv, m0["secured"], fraud,
        validation, cs is not None, rate)
    strengths, concerns = build_explanation(app, {
        "credit_score": cs, "dti": dti, "ltv": ltv, "secured": m0["secured"]})
    checks = policy_checks(app, policy, cs, dti, ltv, m0["secured"], validation)

    res = {"applicant_id": str(app.get("applicant_id", "—")),
           "full_name": str(app.get("full_name", "—")),
           "purpose": app.get("purpose", "—"),
           "term": int(fnum(app.get("term_months"), 0) or 0),
           "loan_amount": loan,
           "applied_on": datetime.now().strftime("%Y-%m-%d %H:%M"),
           "validation": validation, "fraud": fraud,
           "score": score, "components": comp, "missing_components": missing_comp,
           "grade": grade, "pd": pd_v, "lgd": lgd, "ead": ead, "ecl": ecl,
           "rate": rate, "payment": m1["payment"], "dti": dti, "dscr": m1["dscr"],
           "residual": m1["residual"], "ltv": ltv, "secured": m0["secured"],
           "loan_to_income": lti, "credit_score": cs,
           "decision": decision, "reasons": reasons, "conditions": conditions,
           "strengths": strengths, "concerns": concerns, "policy_checks": checks}

    if log_audit:
        st.session_state.setdefault("audit", []).append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "applicant_id": res["applicant_id"], "name": res["full_name"],
            "decision": decision, "score": score, "grade": grade,
            "pd": round(pd_v, 4), "ecl": round(ecl, 2)})
    return res

def export_json(res):
    payload = {k: v for k, v in res.items() if k != "policy_checks"}
    payload["validation"] = {k: [str(x) for x in v]
                             for k, v in res["validation"].items()}
    return json.dumps(payload, default=str, indent=2)

def build_html_report(res):
    color, icon = DECISION_STYLE.get(res["decision"], ("#64748b", "•"))
    def row(k, v):
        return (f"<tr><td style='padding:6px 10px;border-bottom:1px solid #eee'>{k}</td>"
                f"<td style='padding:6px 10px;border-bottom:1px solid #eee'><b>{v}</b></td></tr>")
    lis = lambda items: "".join(f"<li>{i}</li>" for i in items) or "<li>None</li>"
    return f"""<html><body style="font-family:Segoe UI,Arial;max-width:820px;margin:24px auto;color:#111">
    <div style="background:{color};color:#fff;padding:18px 22px;border-radius:12px">
      <h2 style="margin:0">Credit Assessment Report</h2>
      <p style="margin:4px 0">{res['applicant_id']} • {res['full_name']} • {res['applied_on']}</p>
      <p style="margin:10px 0 0;font-size:1.2rem;font-weight:800">{icon} {res['decision'].upper()}
       — Score {res['score']}/100 (Grade {res['grade']})</p>
    </div>
    <table style="border-collapse:collapse;width:100%;margin:14px 0">
      {row('Requested', f"{res['purpose']} — {fmt_money(res['loan_amount'])} over {res['term']} months")}
      {row('Monthly payment (recommended)', fmt_money(res['payment']))}
      {row('Recommended rate', f"{res['rate']:.2f}%")}
      {row('DTI', fmt_pct(res['dti']))}
      {row('DSCR', '—' if res['dscr'] is None else f"{res['dscr']:.2f}x")}
      {row('LTV', fmt_pct(res['ltv']) if res['secured'] else 'Unsecured')}
      {row('PD (12m)', f"{res['pd'] * 100:.2f}%")}
      {row('LGD', f"{res['lgd'] * 100:.0f}%")}
      {row('EAD', fmt_money(res['ead']))}
      {row('Expected Credit Loss', fmt_money(res['ecl']))}
    </table>
    <h3>Decision rationale</h3><ul>{lis(res['reasons'])}</ul>
    <h3>Conditions</h3><ul>{lis(res['conditions'])}</ul>
    <h3>Strengths</h3><ul>{lis(res['strengths'])}</ul>
    <h3>Concerns</h3><ul>{lis(res['concerns'])}</ul>
    <p style="color:#64748b;font-size:.8rem">Generated by CreditRisk AI Agent v{APP_VERSION} —
    synthetic demonstration only; not a real credit decision.</p></body></html>"""

# ==================================================== 10. DATA GENERATION ===
def generate_sample_applicants(n=48, seed=42):
    rng = random.Random(seed)
    base = (["prime"] * 15 + ["near_prime"] * 14 + ["subprime"] * 11
            + ["deep_subprime"] * 6 + ["fraudish"] * 3)
    rng.shuffle(base)
    profiles = (base * ((n // len(base)) + 1))[:n]
    rows = []
    for i in range(n):
        pid, prof = f"APP-{1001 + i}", profiles[i]
        first, last = rng.choice(FIRST), rng.choice(LAST)
        if prof == "prime":
            age, tenure = rng.randint(30, 55), round(rng.uniform(4, 18), 1)
            income, cs = rng.randint(75_000, 190_000), rng.randint(720, 820)
            delinq, bk = 0, False
            hist, util = round(rng.uniform(8, 22), 1), round(rng.uniform(0.03, 0.30), 2)
            debt, purpose = rng.randint(250, 1200), rng.choice(PURPOSES)
        elif prof == "near_prime":
            age, tenure = rng.randint(26, 60), round(rng.uniform(2, 9), 1)
            income, cs = rng.randint(48_000, 110_000), rng.randint(665, 725)
            delinq, bk = rng.choice([0, 0, 1]), False
            hist, util = round(rng.uniform(4, 14), 1), round(rng.uniform(0.15, 0.55), 2)
            debt, purpose = rng.randint(300, 1600), rng.choice(PURPOSES)
        elif prof == "subprime":
            age, tenure = rng.randint(23, 62), round(rng.uniform(0.5, 5), 1)
            income, cs = rng.randint(28_000, 65_000), rng.randint(585, 665)
            delinq, bk = rng.choice([1, 1, 2]), False
            hist, util = round(rng.uniform(2, 9), 1), round(rng.uniform(0.45, 0.85), 2)
            debt, purpose = rng.randint(400, 1800), rng.choice(PURPOSES)
        elif prof == "deep_subprime":
            age, tenure = rng.randint(21, 60), round(rng.uniform(0, 3), 1)
            income, cs = rng.randint(19_000, 38_000), rng.randint(500, 585)
            delinq, bk = rng.choice([2, 3, 4]), rng.random() < 0.4
            hist, util = round(rng.uniform(1, 7), 1), round(rng.uniform(0.70, 0.97), 2)
            debt, purpose = rng.randint(500, 2000), rng.choice(PURPOSES)
        else:  # fraudish — good on paper, fraudulent signals
            age, tenure = rng.randint(24, 50), round(rng.uniform(1, 6), 1)
            income, cs = rng.randint(60_000, 120_000), rng.randint(670, 740)
            delinq, bk = 0, False
            hist, util = round(rng.uniform(3, 12), 1), round(rng.uniform(0.10, 0.40), 2)
            debt, purpose = rng.randint(300, 900), rng.choice(PURPOSES)

        if purpose == "Home Purchase":
            amount = max(int(income * rng.uniform(2.0, 3.4) // 1000 * 1000), 50_000); term = 360
        elif purpose == "Auto Loan":
            amount = max(int(income * rng.uniform(0.3, 0.9) // 500 * 500), 5_000); term = rng.choice([36, 48, 60])
        elif purpose == "Education":
            amount = max(int(income * rng.uniform(0.4, 1.2) // 500 * 500), 3_000); term = rng.choice([60, 84, 120])
        elif purpose == "Small Business":
            amount = max(int(income * rng.uniform(0.5, 1.6) // 500 * 500), 5_000); term = rng.choice([36, 60, 84])
        else:
            amount = max(int(income * rng.uniform(0.15, 0.8) // 500 * 500), 3_000); term = rng.choice([12, 24, 36, 48, 60])

        if purpose == "Home Purchase":
            ctype = "Residential Property"; cval = int(amount * rng.uniform(1.05, 1.60) // 1000 * 1000)
        elif purpose == "Auto Loan":
            ctype = "Vehicle"; cval = int(amount * rng.uniform(1.00, 1.35) // 100 * 100)
        elif purpose == "Small Business" and rng.random() < 0.5:
            ctype = "Commercial Property"; cval = int(amount * rng.uniform(1.10, 1.50) // 1000 * 1000)
        elif rng.random() < 0.15:
            ctype = "Cash / Fixed Deposit"; cval = int(amount * rng.uniform(1.2, 2.0) // 100 * 100)
        else:
            ctype, cval = "None (Unsecured)", np.nan
        down = int(amount * 0.10 // 100 * 100) if ctype == "Residential Property" else 0

        if prof == "fraudish":
            domain = "mailinator.com" if rng.random() < 0.6 else "tempmail.com"
            email = f"{first.lower()}.{last.lower()}{rng.randint(1, 99)}@{domain}"
            phone = "555-0100"                                   # deliberate duplicate
        else:
            email = f"{first.lower()}.{last.lower()}{rng.randint(10, 999)}@{rng.choice(['gmail.com', 'yahoo.com', 'outlook.com'])}"
            phone = f"555-{rng.randint(200, 989)}-{rng.randint(1000, 9999)}"

        emp = "Salaried - Permanent" if prof in ("prime", "fraudish") else \
            rng.choice(["Salaried - Permanent", "Salaried - Contract", "Self-Employed"])
        if prof == "deep_subprime" and rng.random() < 0.2:
            emp = "Unemployed"

        rows.append({"applicant_id": pid, "full_name": f"{first} {last}", "age": age,
                     "employment_status": emp, "employer": rng.choice(EMPLOYERS),
                     "job_tenure_years": tenure, "annual_income": income,
                     "monthly_debt": debt, "credit_score": cs, "delinq_24m": delinq,
                     "prior_bankruptcy": bk, "credit_history_years": hist,
                     "revolving_utilization": util, "email": email, "phone": phone,
                     "loan_amount": amount, "purpose": purpose, "term_months": term,
                     "offered_rate": round(rng.uniform(7.5, 13.5), 2),
                     "collateral_type": ctype, "collateral_value": cval,
                     "down_payment": down,
                     "application_date": (datetime.now() - timedelta(days=rng.randint(0, 30))).strftime("%Y-%m-%d")})
    df = pd.DataFrame(rows)
    df.loc[df.sample(frac=0.06, random_state=1).index, "credit_score"] = np.nan
    df.loc[df.sample(frac=0.04, random_state=2).index, "annual_income"] = np.nan
    df.loc[df.sample(frac=0.05, random_state=3).index, "collateral_value"] = np.nan
    df.loc[df.index[5], "age"] = 17        # deliberate policy violation
    return df

def generate_sample_loanbook(n=64, seed=7):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        prod = rng.choices(["Mortgage", "Auto", "Personal", "Business", "Credit Card"],
                           weights=[30, 22, 25, 15, 8])[0]
        orig = {"Mortgage": rng.randint(150_000, 650_000), "Auto": rng.randint(12_000, 60_000),
                "Personal": rng.randint(3_000, 40_000), "Business": rng.randint(25_000, 250_000),
                "Credit Card": rng.randint(2_000, 15_000)}[prod]
        orig = int(orig // 100 * 100)
        term = {"Mortgage": 360, "Auto": 60, "Personal": 48, "Business": 84, "Credit Card": 36}[prod]
        months = rng.randint(1, min(term, 200))
        bal = max(orig * (1 - months / term), orig * 0.05)
        dpd = rng.choices([0, 1, 31, 61, 95, 180], weights=[70, 12, 7, 5, 4, 2])[0]
        dpd = {"1": rng.randint(1, 30), "31": rng.randint(31, 60),
               "61": rng.randint(61, 90), "95": rng.randint(91, 119)}.get(str(dpd), dpd)
        rows.append({"loan_id": f"LN-{2001 + i}",
                     "borrower": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
                     "product": prod,
                     "origination_date": (datetime.now() - timedelta(days=months * 30)).strftime("%Y-%m-%d"),
                     "original_amount": orig, "current_balance": round(bal, 2),
                     "interest_rate": round(rng.uniform(4.5, 17.9), 2),
                     "term_months": term, "months_paid": months, "dpd": dpd,
                     "status": dpd_status(dpd), "credit_score": rng.randint(540, 825)})
    return pd.DataFrame(rows)

def fetch_bureau_report(applicant_id, stated_income):
    """Deterministic simulated credit-bureau pull (hash-seeded per applicant)."""
    seed = int(hashlib.md5(str(applicant_id).encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    factor = rng.choices([1.0, 1.0, 1.0, 1.0, 1.0, 0.55, 1.45], k=1)[0]
    return {"bureau": "SimBureau (synthetic)",
            "pulled_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "credit_score": rng.randint(520, 830),
            "bureau_annual_income": round((stated_income or 0) * factor, 2),
            "delinq_24m": rng.choices([0, 1, 2, 3], weights=[60, 25, 10, 5])[0],
            "open_accounts": rng.randint(2, 16),
            "hard_inquiries_6m": rng.randint(0, 8),
            "revolving_utilization": round(rng.uniform(0.02, 0.95), 2),
            "oldest_account_years": round(rng.uniform(0.5, 24), 1),
            "public_records": rng.choices([0, 1], weights=[92, 8])[0]}

def portfolio_analytics(book, stress=1.0):
    df = book.copy()
    if "status" not in df.columns:
        df["status"] = df["dpd"].apply(dpd_status)
    df["pd_est"] = df["status"].map(PORTFOLIO_PD)
    df["lgd_est"] = df["product"].map(PORTFOLIO_LGD).fillna(0.75)
    df["ecl"] = df["current_balance"] * df["pd_est"] * df["lgd_est"] * stress
    return df

def save_to_sqlite(df, db_path="demo_bank.db", table="applications"):
    con = sqlite3.connect(db_path)
    df.to_sql(table, con, if_exists="replace", index=False)
    con.close()

def load_from_sqlite(db_path="demo_bank.db", table="applications"):
    con = sqlite3.connect(db_path)
    df = pd.read_sql(f"SELECT * FROM {table}", con)
    con.close()
    return df

# ==================================================== 11. UI HELPERS ========
def apply_css():
    st.markdown("""<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    html, body, [class*="css"] { font-family:'Inter','Segoe UI',sans-serif; }
    .stApp { background:#f4f6fb; }
    .block-container { padding-top:1.4rem; }
    .hero { background:linear-gradient(120deg,#0f2a5f 0%,#1d4ed8 55%,#3b82f6 100%);
            color:#fff; padding:24px 28px; border-radius:16px; margin-bottom:16px; }
    .hero h1 { margin:0; font-size:1.55rem; font-weight:800; }
    .hero p { margin:6px 0 0; opacity:.92; font-size:.93rem; }
    .card { background:#fff; border:1px solid #e6e9f2; border-radius:14px;
            padding:14px 16px; box-shadow:0 1px 3px rgba(16,24,40,.06); }
    .badge { display:inline-block; padding:7px 18px; border-radius:999px; color:#fff;
             font-weight:800; letter-spacing:.4px; font-size:.92rem; }
    .chip { display:inline-block; padding:2px 10px; border-radius:999px;
            font-size:.72rem; font-weight:700; color:#fff; margin-left:8px; }
    .small { color:#64748b; font-size:.8rem; }
    #MainMenu { visibility:hidden; } footer { visibility:hidden; }
    </style>""", unsafe_allow_html=True)

def hero(title, subtitle):
    st.markdown(f"<div class='hero'><h1>{title}</h1><p>{subtitle}</p></div>",
                unsafe_allow_html=True)

def kpi_card(label, value, sub="", accent="#2563eb"):
    return (f"<div class='card' style='border-left:5px solid {accent};margin-bottom:10px'>"
            f"<div class='small' style='text-transform:uppercase;letter-spacing:.5px'>{label}</div>"
            f"<div style='font-size:1.25rem;font-weight:800;color:#0f172a'>{value}</div>"
            f"<div class='small'>{sub}</div></div>")

def decision_badge(decision):
    color, icon = DECISION_STYLE.get(decision, ("#64748b", "•"))
    return f"<span class='badge' style='background:{color}'>{icon} {decision.upper()}</span>"

def dti_color(dti):
    if dti is None: return "#94a3b8"
    if dti <= 0.36: return "#16a34a"
    if dti <= 0.43: return "#d97706"
    return "#dc2626"

def score_gauge(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=float(score),
        number={"font": {"size": 34}},
        title={"text": "<b>Composite Credit Score</b>"},
        gauge={"axis": {"range": [0, 100]},
               "bar": {"color": "#111827", "thickness": 0.22},
               "steps": [{"range": [0, 45], "color": "#fecaca"},
                         {"range": [45, 60], "color": "#fde68a"},
                         {"range": [60, 75], "color": "#bfdbfe"},
                         {"range": [75, 100], "color": "#bbf7d0"}],
               "threshold": {"line": {"color": "#1d4ed8", "width": 3},
                             "value": float(st.session_state["policy"]["score_approve"])}}))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=10),
                      paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

# ==================================================== 12. PAGES =============
def page_overview():
    hero("🏦 CreditRisk AI Agent",
         "End-to-end loan origination support: data quality → fraud checks → credit metrics → "
         "risk scoring → lending decision → portfolio monitoring.")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("📥 Data Import", "CSV · Excel · SQLite · Bureau",
                         "Validate schema & quality on load", "#2563eb"), unsafe_allow_html=True)
    c2.markdown(kpi_card("🧾 Underwriting", "DTI · LTV · DSCR · EAD",
                         "Affordability & collateral analysis", "#7c3aed"), unsafe_allow_html=True)
    c3.markdown(kpi_card("🧠 Risk Engine", "Scorecard · PD · LGD · ECL",
                         "Grade A-E with risk-based pricing", "#0ea5e9"), unsafe_allow_html=True)
    c4.markdown(kpi_card("📈 Portfolio", "Delinquency · Stress · ECL",
                         "Watchlist & concentration monitoring", "#d97706"), unsafe_allow_html=True)

    st.markdown("##### How a lending decision is made")
    steps = [("1", "Ingest", "Application data + simulated bureau pull"),
             ("2", "Validate", "Missing fields, ranges, cross-field consistency"),
             ("3", "Screen", "Fraud & identity inconsistency detection"),
             ("4", "Measure", "Payment, DTI, LTV, DSCR, EAD"),
             ("5", "Score", "Weighted scorecard → PD → LGD → ECL"),
             ("6", "Decide", "Approve / Conditions / Review / Reject + reasons")]
    cols = st.columns(6)
    for col, (n, t, d) in zip(cols, steps):
        col.markdown(f"<div class='card' style='text-align:center'>"
                     f"<div style='font-size:1.4rem;font-weight:800;color:#1d4ed8'>{n}</div>"
                     f"<div style='font-weight:700'>{t}</div>"
                     f"<div class='small'>{d}</div></div>", unsafe_allow_html=True)

    st.markdown("##### Metric reference")
    st.markdown("""
| Metric | Formula | What it tells you |
|---|---|---|
| **DTI** | (Monthly debts + new payment) ÷ Gross monthly income | Affordability / repayment burden |
| **LTV** | Loan ÷ Collateral value | Collateral protection |
| **DSCR** | Monthly income ÷ Total monthly obligations | Coverage of obligations |
| **EAD** | Loan × (1 + fee factor) | Exposure at default |
| **PD** | Scorecard score → calibrated curve | Probability of default (12m) |
| **LGD** | 1 − collateral recovery (haircut-adjusted) | Loss severity if default |
| **ECL** | PD × LGD × EAD | Expected credit loss (IFRS 9 style) |
""")


    c2.button("🧾 Try an assessment", on_click=_go_application)
    st.caption("⚠️ Demo uses synthetic data and a simulated bureau. "
               "Decisions are illustrative, not financial advice.")
    def _load_demo():
        st.session_state["apps_df"] = generate_sample_applicants()
        st.session_state["book_df"] = generate_sample_loanbook()

    c1, c2, c3 = st.columns([1, 1, 2])
    c1.button("⚡ Load demo data", type="primary", on_click=_load_demo)
    c2.button("🧾 Try an assessment", on_click=go_to_application)
    st.caption("⚠️ Demo uses synthetic data and a simulated bureau. "
               "Decisions are illustrative, not financial advice.")
def page_import():
    hero("📥 Data Import & Validation",
         "Load applications from files, a demo database, or generate synthetic data. "
         "Every source passes through the same quality gate.")
    tab_sample, tab_upload, tab_db, tab_bureau = st.tabs(
        ["⚡ Sample Data", "📄 Upload CSV / Excel", "🗄️ SQLite Database", "🧪 Credit Bureau"])

    with tab_sample:
        c1, c2 = st.columns(2)
        if c1.button("Generate sample applications (48)", type="primary"):
            st.session_state["apps_df"] = generate_sample_applicants()
            st.success("Applications loaded into the session.")
        if c2.button("Generate sample loan book (64)", type="primary"):
            st.session_state["book_df"] = generate_sample_loanbook()
            st.success("Loan book loaded into the session.")
        if st.session_state["apps_df"] is not None:
            st.markdown("**Applications preview**")
            st.dataframe(st.session_state["apps_df"].head(8), use_container_width=True, hide_index=True)
        if st.session_state["book_df"] is not None:
            st.markdown("**Loan book preview**")
            st.dataframe(st.session_state["book_df"].head(8), use_container_width=True, hide_index=True)

    with tab_upload:
        up = st.file_uploader("Upload a CSV or Excel file of loan applications",
                              type=["csv", "xlsx", "xls"])
        if up is not None:
            try:
                if up.name.lower().endswith((".xlsx", ".xls")):
                    df = pd.read_excel(up)
                else:
                    df = pd.read_csv(up)
            except Exception as e:
                st.error(f"Could not read file: {e} (for Excel, ensure openpyxl is installed)")
                df = None
            if df is not None:
                st.write(f"**Shape:** {df.shape[0]} rows × {df.shape[1]} columns")
                miss = (df.isna().mean() * 100).round(1)
                st.markdown("**Missing values (%) by column (top 10)**")
                st.dataframe(miss[miss > 0].sort_values(ascending=False).head(10).to_frame("missing %"),
                             use_container_width=True)
                absent = [c for c in REQUIRED_FIELDS if c not in df.columns]
                if absent:
                    st.warning("Missing recommended columns: " + ", ".join(absent))
                else:
                    st.success("All required columns present ✔")
                if st.button("Set as active application pool"):
                    st.session_state["apps_df"] = df
                    st.success(f"Loaded {len(df)} applications into the session.")

    with tab_db:
        st.markdown("The agent can round-trip data through a SQLite database "
                    "(a stand-in for a core banking system).")
        if st.button("💾 Create demo SQLite DB & load", type="primary"):
            df = generate_sample_applicants()
            save_to_sqlite(df)
            st.session_state["apps_df"] = load_from_sqlite()
            st.success("Created demo_bank.db and loaded applications from SQLite.")
        with st.expander("🔌 Connecting your real database (reference snippet)"):
            st.code("""# pip install sqlalchemy psycopg2-binary
# from sqlalchemy import create_engine
# engine = create_engine("postgresql://user:pass@host:5432/bank")
# df = pd.read_sql("SELECT * FROM loan_applications", engine)
# st.session_state["apps_df"] = df""", language="python")

    with tab_bureau:
        if st.session_state["apps_df"] is None:
            st.info("Load sample data or upload a file first.")
        else:
            apps = st.session_state["apps_df"]
            aid = st.selectbox("Applicant", apps["applicant_id"].astype(str).tolist())
            row = apps[apps["applicant_id"].astype(str) == aid].iloc[0]
            if st.button("🧪 Pull simulated bureau report", type="primary"):
                rep = fetch_bureau_report(aid, fnum(row.get("annual_income")))
                st.session_state["bureau_cache"][str(aid)] = rep
            rep = st.session_state["bureau_cache"].get(str(aid))
            if rep:
                st.markdown(f"**Report for {row['full_name']}** — {rep['bureau']} @ {rep['pulled_at']}")
                left, right = st.columns(2)
                items = list(rep.items())
                for i, (k, v) in enumerate(items):
                    (left if i % 2 == 0 else right).markdown(
                        f"<div class='card' style='padding:6px 12px;margin-bottom:6px'>"
                        f"<span class='small'>{k}</span><br><b>{v}</b></div>", unsafe_allow_html=True)
                st.caption("Bureau reports are attached automatically during single-application "
                           "assessments and batch scoring.")

def page_application():
    hero("🧾 New Application Assessment",
         "Enter an application, optionally attach a simulated bureau report, and receive a "
         "transparent, fully explained credit decision.")
    left, right = st.columns([7, 5])

    with left:
        apps = st.session_state["apps_df"]
        if apps is not None and st.button("🎲 Prefill from a sample application"):
            r = apps.sample(1).iloc[0]
            st.session_state["f_name"] = str(r.get("full_name", "Sample Borrower"))
            st.session_state["f_age"] = int(fnum(r.get("age"), 35))
            st.session_state["f_emp"] = r.get("employment_status") if r.get("employment_status") in EMPLOYMENT else "Salaried - Permanent"
            st.session_state["f_employer"] = str(r.get("employer", "Initech Ltd"))
            st.session_state["f_tenure"] = float(fnum(r.get("job_tenure_years"), 4))
            st.session_state["f_income"] = int(fnum(r.get("annual_income"), 80_000))
            st.session_state["f_debt"] = int(fnum(r.get("monthly_debt"), 800))
            st.session_state["f_util"] = int((fnum(r.get("revolving_utilization"), 0.3) or 0) * 100)
            st.session_state["f_delinq"] = int(fnum(r.get("delinq_24m"), 0))
            st.session_state["f_hist"] = float(fnum(r.get("credit_history_years"), 8))
            st.session_state["f_bk"] = bool(r.get("prior_bankruptcy") in (True, "True", 1))
            cs = fnum(r.get("credit_score"))
            st.session_state["f_nocs"] = cs is None
            st.session_state["f_cs"] = int(cs) if cs else 650
            st.session_state["f_email"] = str(r.get("email", ""))
            st.session_state["f_phone"] = str(r.get("phone", ""))
            st.session_state["f_amount"] = int(fnum(r.get("loan_amount"), 25_000))
            st.session_state["f_purpose"] = r.get("purpose") if r.get("purpose") in PURPOSES else "Personal Loan"
            st.session_state["f_term"] = int(fnum(r.get("term_months"), 48))
            st.session_state["f_rate"] = float(fnum(r.get("offered_rate"), 10.0))
            st.session_state["f_ctype"] = r.get("collateral_type") if r.get("collateral_type") in COLLATERAL_TYPES else "None (Unsecured)"
            st.session_state["f_cval"] = int(fnum(r.get("collateral_value"), 0) or 0)
            st.session_state["f_down"] = int(fnum(r.get("down_payment"), 0) or 0)
            st.rerun()

        with st.expander("👤 Applicant & KYC", expanded=True):
            c1, c2 = st.columns(2)
            c1.text_input("Full name", "Jane Borrower", key="f_name")
            c2.number_input("Age", 18, 100, 34, key="f_age")
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Employment status", EMPLOYMENT, key="f_emp")
            c2.text_input("Employer", "Initech Ltd", key="f_employer")
            c3.number_input("Job tenure (years)", 0.0, 45.0, 5.0, 0.5, key="f_tenure")
            c1, c2 = st.columns(2)
            c1.text_input("Email", "jane.doe@example.com", key="f_email")
            c2.text_input("Phone", "555-0142", key="f_phone")

        with st.expander("💰 Financial profile", expanded=True):
            c1, c2, c3 = st.columns(3)
            c1.number_input("Annual income ($)", 0, 5_000_000, 85_000, 1000, key="f_income")
            c2.number_input("Existing monthly debt ($)", 0, 100_000, 900, 50, key="f_debt")
            c3.number_input("Revolving utilization (%)", 0, 100, 30, key="f_util")
            c1, c2, c3 = st.columns(3)
            c1.number_input("Delinquencies (last 24m)", 0, 12, 0, key="f_delinq")
            c2.number_input("Credit history (years)", 0.0, 50.0, 8.0, 0.5, key="f_hist")
            c3.checkbox("Prior bankruptcy", key="f_bk")
            no_score = st.checkbox("Credit score unavailable (thin file)", key="f_nocs")
            c1, _ = st.columns(2)
            c1.number_input("Bureau credit score", 300, 850, 705, key="f_cs", disabled=no_score)

        with st.expander("🏦 Loan request & collateral", expanded=True):
            c1, c2 = st.columns(2)
            c1.number_input("Loan amount ($)", 500, 5_000_000, 25_000, 500, key="f_amount")
            c2.selectbox("Purpose", PURPOSES, key="f_purpose")
            c1, c2, c3 = st.columns(3)
            c1.selectbox("Term", TERMS, format_func=lambda t: f"{t} months", key="f_term")
            c2.number_input("Indicative rate (%)", 0.0, 30.0, 10.0, 0.25, key="f_rate")
            c3.selectbox("Collateral type", COLLATERAL_TYPES, key="f_ctype")
            c1, c2 = st.columns(2)
            c1.number_input("Collateral value ($)", 0, 5_000_000, 0, 1000, key="f_cval")
            c2.number_input("Down payment ($)", 0, 2_000_000, 0, 500, key="f_down")

        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("🧪 Simulated bureau pull"):
            aid = "FORM-" + hashlib.md5(str(st.session_state["f_name"]).encode()).hexdigest()[:6]
            st.session_state["form_bureau"] = fetch_bureau_report(aid, st.session_state["f_income"])
            st.success("Bureau report attached (see Bureau tab in results).")
        run = b2.button("▶ Run assessment", type="primary")

        if run:
            app = {"applicant_id": f"FORM-{datetime.now().strftime('%Y%m%d%H%M%S')}",
                   "full_name": st.session_state.get("f_name", ""),
                   "age": st.session_state.get("f_age"),
                   "employment_status": st.session_state.get("f_emp"),
                   "employer": st.session_state.get("f_employer"),
                   "job_tenure_years": st.session_state.get("f_tenure"),
                   "annual_income": st.session_state.get("f_income"),
                   "monthly_debt": st.session_state.get("f_debt"),
                   "credit_score": None if st.session_state.get("f_nocs") else st.session_state.get("f_cs"),
                   "delinq_24m": st.session_state.get("f_delinq"),
                   "prior_bankruptcy": st.session_state.get("f_bk", False),
                   "credit_history_years": st.session_state.get("f_hist"),
                   "revolving_utilization": (st.session_state.get("f_util", 0) or 0) / 100.0,
                   "email": st.session_state.get("f_email", ""),
                   "phone": st.session_state.get("f_phone", ""),
                   "loan_amount": st.session_state.get("f_amount"),
                   "purpose": st.session_state.get("f_purpose"),
                   "term_months": st.session_state.get("f_term"),
                   "offered_rate": st.session_state.get("f_rate"),
                   "collateral_type": st.session_state.get("f_ctype"),
                   "collateral_value": st.session_state.get("f_cval"),
                   "down_payment": st.session_state.get("f_down")}
            with st.spinner("Running validation, fraud screening and risk scoring…"):
                st.session_state["last_result"] = run_assessment(
                    app, st.session_state["policy"],
                    bureau=st.session_state.get("form_bureau"),
                    all_apps=st.session_state["apps_df"])

    with right:
        res = st.session_state.get("last_result")
        if res is None:
            st.markdown("<div class='card'><div class='small'>Results will appear here. "
                        "Fill the form and press <b>▶ Run assessment</b>.</div></div>",
                        unsafe_allow_html=True)
            return
        color, icon = DECISION_STYLE[res["decision"]]
        st.markdown(
            f"""<div class='card' style='border-left:6px solid {color}'>
            <div style='display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap'>
              <div><div class='small'>{res['applicant_id']} • {res['applied_on']}</div>
              <div style='font-weight:800'>{res['full_name']} — {res['purpose']}, {fmt_money(res['loan_amount'])} / {res['term']}m</div></div>
              {decision_badge(res['decision'])}
            </div></div>""", unsafe_allow_html=True)

        gc, kc = st.columns([1, 1.5])
        with gc:
            score_gauge(res["score"])
        with kc:
            cards = [
                ("Monthly payment", fmt_money(res["payment"]) + " /mo", f"at {res['rate']:.2f}% recommended", "#2563eb"),
                ("DTI", fmt_pct(res["dti"]), "vs 36% approve / 50% hard cap", dti_color(res["dti"])),
                ("DSCR", "—" if res["dscr"] is None else f"{res['dscr']:.2f}x", "income ÷ obligations", "#0ea5e9"),
                ("LTV", fmt_pct(res["ltv"]) if res["secured"] else "Unsecured", "loan ÷ collateral value", "#8b5cf6"),
                ("PD (12m)", f"{res['pd'] * 100:.2f}%", "probability of default", "#dc2626"),
                ("LGD", f"{res['lgd'] * 100:.0f}%", "loss given default", "#b91c1c"),
                ("EAD", fmt_money(res["ead"]), "exposure at default", "#7c3aed"),
                ("ECL", fmt_money(res["ecl"]), "PD × LGD × EAD", "#111827"),
                ("Residual income", fmt_money(res["residual"]) + " /mo", "after all obligations", "#16a34a"),
                ("Grade", f"{res['grade']} — {GRADE_LABEL[res['grade']]}", "risk-based pricing tier", "#d97706"),
            ]
            for i in range(0, len(cards), 2):
                c1, c2 = st.columns(2)
                c1.markdown(kpi_card(*cards[i]), unsafe_allow_html=True)
                if i + 1 < len(cards):
                    c2.markdown(kpi_card(*cards[i + 1]), unsafe_allow_html=True)

        t1, t2, t3, t4, t5, t6 = st.tabs(["🧠 Explanation", "🛡️ Policy", "🚨 Fraud",
                                          "🧹 Data Quality", "🧪 Bureau", "⬇️ Export"])
        with t1:
            st.markdown("**Why this decision**")
            for r in res["reasons"]:
                st.markdown(f"- {r}")
            st.markdown("**Strengths**")
            for s in res["strengths"]:
                st.markdown(f"- ✅ {s}")
            st.markdown("**Concerns**")
            for c in res["concerns"]:
                st.markdown(f"- ⚠️ {c}")
            if res["conditions"]:
                st.markdown("**Conditions to apply**")
                for c in res["conditions"]:
                    st.markdown(f"- 📌 {c}")
            with st.expander("Scorecard component breakdown"):
                comp = res["components"]
                dfc = pd.DataFrame([{"Component": k.title(), "Subscore (0-100)": v,
                                     "Weight": SCORE_WEIGHTS[k]} for k, v in comp.items()])
                st.dataframe(dfc, use_container_width=True, hide_index=True)
                if res["missing_components"]:
                    st.caption("Missing components were dropped and weights renormalised: "
                               + ", ".join(res["missing_components"]))
        with t2:
            for _, r in res["policy_checks"].iterrows():
                cmap = {"Pass": "#16a34a", "Warning": "#d97706", "Fail": "#dc2626"}
                icm = {"Pass": "✅", "Warning": "⚠️", "Fail": "⛔"}
                st.markdown(f"<div class='card' style='padding:8px 14px;margin-bottom:6px'>"
                            f"<b>{icm[r['Status']]} {r['Policy Check']}</b>"
                            f"<span class='chip' style='background:{cmap[r['Status']]}'>{r['Status']}</span>"
                            f"<div class='small'>{r['Detail']}</div></div>", unsafe_allow_html=True)
        with t3:
            if not res["fraud"]:
                st.success("No fraud indicators detected ✔")
            for f in res["fraud"]:
                cmap = {"High": "#dc2626", "Medium": "#d97706", "Low": "#64748b"}
                st.markdown(f"<div class='card' style='padding:8px 14px;margin-bottom:6px'>"
                            f"<b>🚨 {f['check']}</b>"
                            f"<span class='chip' style='background:{cmap[f['severity']]}'>{f['severity']}</span>"
                            f"<div class='small'>{f['detail']}</div></div>", unsafe_allow_html=True)
        with t4:
            v = res["validation"]
            if v["errors"]:
                st.error("**Errors**\n\n" + "\n".join(f"- {e}" for e in v["errors"]))
            if v["warnings"]:
                st.warning("**Warnings**\n\n" + "\n".join(f"- {w}" for w in v["warnings"]))
            if v["missing"]:
                st.info("**Missing required fields**\n\n" + "\n".join(f"- {m}" for m in v["missing"]))
            if not (v["errors"] or v["warnings"] or v["missing"]):
                st.success("Data quality is clean ✔")
        with t5:
            rep = st.session_state.get("form_bureau")
            if rep:
                st.json(rep)
            else:
                st.info("No bureau report attached. Use “🧪 Simulated bureau pull” before running.")
        with t6:
            st.download_button("⬇️ Download decision report (HTML)",
                               build_html_report(res), file_name=f"report_{res['applicant_id']}.html",
                               mime="text/html")
            st.download_button("⬇️ Download decision data (JSON)",
                               export_json(res), file_name=f"decision_{res['applicant_id']}.json",
                               mime="application/json")

def page_batch():
    hero("📊 Batch Scoring", "Score the entire application pool with one click — "
         "each row runs the full pipeline (bureau pull, validation, fraud, score, decision).")
    apps = st.session_state["apps_df"]
    if apps is None:
        st.info("No applications loaded. Load sample data from Overview or Data Import.")
        if st.button("⚡ Load sample applications", type="primary"):
            st.session_state["apps_df"] = generate_sample_applicants()
            st.rerun()
        return

    if st.button("▶ Score all applications", type="primary"):
        out = []
        with st.spinner("Scoring…"):
            for _, r in apps.iterrows():
                app = {k: r.get(k) for k in APP_FIELDS}
                bureau = fetch_bureau_report(app.get("applicant_id"),
                                             fnum(app.get("annual_income")))
                out.append(run_assessment(app, st.session_state["policy"],
                                          bureau=bureau, all_apps=apps))
        st.session_state["batch_results"] = out

    rows = st.session_state.get("batch_results")
    if not rows:
        return
    show = pd.DataFrame([{
        "applicant_id": r["applicant_id"], "Applicant": r["full_name"],
        "Score": r["score"], "Grade": r["grade"], "DTI": fmt_pct(r["dti"]),
        "LTV": fmt_pct(r["ltv"]) if r["secured"] else "Unsec.",
        "PD": f"{r['pd'] * 100:.2f}%", "ECL": fmt_money(r["ecl"]),
        "Rate": f"{r['rate']:.2f}%",
        "Decision": f"{DECISION_STYLE[r['decision']][1]} {r['decision']}",
        "_decision": r["decision"]} for r in rows])
    counts = show["_decision"].value_counts().reindex(DECISION_ORDER).fillna(0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("✅ Approve", int(counts["Approve"]))
    c2.metric("🟡 Conditional", int(counts["Approve with Conditions"]))
    c3.metric("🔎 Manual Review", int(counts["Manual Review"]))
    c4.metric("⛔ Reject", int(counts["Reject"]))
    c5.metric("💸 Total ECL", fmt_money(sum(r["ecl"] for r in rows)))

    cdf = counts.rename_axis("Decision").reset_index(name="Applications")
    fig = px.bar(cdf, x="Decision", y="Applications", color="Decision",
                 color_discrete_map={d: s[0] for d, s in DECISION_STYLE.items()})
    fig.update_layout(showlegend=False, height=280)
    st.plotly_chart(fig, use_container_width=True)

    pick = st.multiselect("Filter by decision", DECISION_ORDER, default=DECISION_ORDER)
    view = show[show["_decision"].isin(pick)]
    st.dataframe(view.drop(columns="_decision"), use_container_width=True, hide_index=True,
                 column_config={"Score": st.column_config.ProgressColumn(
                     "Score", min_value=0, max_value=100, format="%.0f")})

    st.markdown("##### Investigate a single decision")
    aid = st.selectbox("Applicant", [r["applicant_id"] for r in rows])
    r = next(x for x in rows if x["applicant_id"] == aid)
    st.markdown(f"**{r['full_name']}** — {decision_badge(r['decision'])}".replace("$", ""),
                unsafe_allow_html=True)
    st.markdown("**Rationale:**\n" + "\n".join(f"- {x}" for x in r["reasons"]))
    if r["conditions"]:
        st.markdown("**Conditions:**\n" + "\n".join(f"- 📌 {x}" for x in r["conditions"]))
    if r["fraud"]:
        st.markdown("**Fraud flags:**\n" + "\n".join(
            f"- 🚨 **{f['check']}** ({f['severity']}): {f['detail']}" for f in r["fraud"]))

    st.download_button("⬇️ Download scored applications (CSV)",
                       show.drop(columns="_decision").to_csv(index=False).encode("utf-8"),
                       file_name="scored_applications.csv", mime="text/csv")

def page_portfolio():
    hero("📈 Portfolio Dashboard", "Monitor exposure, delinquency buckets, expected credit "
         "loss and stress scenarios across the booked loan portfolio.")
    book = st.session_state["book_df"]
    if book is None:
        st.info("No loan book loaded.")
        if st.button("⚡ Load sample loan book", type="primary"):
            st.session_state["book_df"] = generate_sample_loanbook()
            st.rerun()
        return
    stress = st.slider("Macro stress multiplier on PD", 1.0, 3.0, 1.0, 0.25,
                       help="Simulates a downturn by scaling PDs upward for ECL.")
    df = portfolio_analytics(book, stress)
    exp = df["current_balance"].sum()
    ecl = df["ecl"].sum()
    delq = df.loc[df["dpd"] > 0, "current_balance"].sum()
    ndelq = int((df["dpd"] > 0).sum())
    ndef = int((df["status"] == "Default").sum())
    war = float(np.average(df["interest_rate"], weights=df["current_balance"]))
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi_card("Outstanding exposure", fmt_money(exp),
                         f"{len(df)} active loans", "#2563eb"), unsafe_allow_html=True)
    c2.markdown(kpi_card("Delinquent exposure", fmt_money(delq),
                         f"{ndelq} loans • {delq / exp:.1%} of book", "#d97706"), unsafe_allow_html=True)
    c3.markdown(kpi_card("Defaults", str(ndef), "accounts in default status", "#dc2626"),
                unsafe_allow_html=True)
    c4.markdown(kpi_card(f"ECL @ {stress:.2f}x stress", fmt_money(ecl),
                         f"{ecl / exp:.2%} of exposure", "#111827"), unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.markdown(kpi_card("Weighted avg. rate", f"{war:.2f}%", "by outstanding balance", "#0ea5e9"),
                unsafe_allow_html=True)
    c2.markdown(kpi_card("Provision suggestion", fmt_money(ecl),
                         "cover ECL per IFRS 9-style staging", "#7c3aed"), unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        pie = px.pie(df, names="status", values="current_balance", hole=0.45,
                     color="status", color_discrete_map=BUCKET_COLORS,
                     title="Exposure by delinquency bucket")
        pie.update_layout(height=340)
        st.plotly_chart(pie, use_container_width=True)
    with c2:
        g = df.groupby("status", as_index=False)["ecl"].sum()
        bar = px.bar(g, x="status", y="ecl", color="status",
                     color_discrete_map=BUCKET_COLORS, title="Expected Credit Loss by bucket")
        bar.update_layout(height=340, showlegend=False)
        st.plotly_chart(bar, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        h = px.histogram(df, x="credit_score", nbins=20, color="status",
                         color_discrete_map=BUCKET_COLORS, title="Borrower score distribution")
        h.update_layout(height=340)
        st.plotly_chart(h, use_container_width=True)
    with c2:
        s = px.scatter(df, x="current_balance", y="interest_rate", color="status",
                       color_discrete_map=BUCKET_COLORS,
                       title="Balance vs rate (risk-priced?)", hover_data=["loan_id", "borrower"])
        s.update_layout(height=340)
        st.plotly_chart(s, use_container_width=True)

    st.markdown("##### 🚨 Watchlist — delinquent or high-risk accounts")
    wl = df[(df["dpd"] > 0) | (df["credit_score"] < 600)].copy()
    wl["ecl"] = wl["ecl"].round(0)
    wl = wl.sort_values("ecl", ascending=False)
    st.dataframe(wl[["loan_id", "borrower", "product", "current_balance", "interest_rate",
                     "dpd", "status", "credit_score", "pd_est", "lgd_est", "ecl"]],
                 use_container_width=True, hide_index=True,
                 column_config={"current_balance": st.column_config.NumberColumn(format="%.0f"),
                                "ecl": st.column_config.NumberColumn(format="%.0f")})
    st.download_button("⬇️ Download watchlist (CSV)",
                       wl.to_csv(index=False).encode("utf-8"),
                       file_name="portfolio_watchlist.csv", mime="text/csv")

def policy_num(label, key, lo, hi, step=1.0, scale=1.0):
    p = st.session_state["policy"]
    val = st.number_input(label, min_value=float(lo), max_value=float(hi),
                          value=float(p[key]) * scale, step=float(step), key=f"pol_{key}")
    p[key] = val / scale

def page_compliance():
    hero("🛡️ Policy & Compliance", "Tune lending policy thresholds, review the regulatory "
         "checklist, and inspect the session audit trail.")
    st.markdown("##### Lending policy parameters (applied live to every assessment)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        policy_num("Min age", "min_age", 18, 25)
        policy_num("Max age", "max_age", 50, 90)
        policy_num("Min annual income", "min_annual_income", 0, 200_000, 1000)
        policy_num("Min bureau score", "min_bureau_score", 300, 700, 10)
    with c2:
        policy_num("DTI — approve", "dti_approve", 0, 60, 1, 100)
        policy_num("DTI — conditional", "dti_conditional", 0, 70, 1, 100)
        policy_num("DTI — hard cap", "dti_hard", 0, 80, 1, 100)
        policy_num("Max delinquencies (24m)", "max_delinq_24m", 0, 10)
    with c3:
        policy_num("LTV — approve", "ltv_approve", 0, 100, 1, 100)
        policy_num("LTV — conditional", "ltv_conditional", 0, 100, 1, 100)
        policy_num("LTV — hard cap", "ltv_hard", 0, 100, 1, 100)
        policy_num("Max loan-to-income (x)", "max_loan_to_income", 1, 12, 0.5)
    with c4:
        policy_num("Score — approve", "score_approve", 50, 95, 1)
        policy_num("Score — conditional", "score_conditional", 30, 85, 1)
        policy_num("Score — review floor", "score_manual_floor", 20, 70, 1)
        policy_num("Base rate (%)", "base_rate", 0, 20, 0.25)

    if st.button("↺ Reset policy to defaults"):
        st.session_state["policy"] = dict(DEFAULT_POLICY)
        st.rerun()

    st.markdown("##### Regulatory & operational checklist (attestation)")
    checks = {
        "KYC identity documents verified for all new applicants": "k1",
        "AML / sanctions screening completed (no watchlist hits)": "k2",
        "Ability-to-repay assessment documented (DTI / DSCR on file)": "k3",
        "Adverse-action notice prepared for any declined applicant": "k4",
        "Applicant consent captured for bureau data pull (FCRA/GDPR-style)": "k5",
        "Fair-lending review: no decision based on protected attributes": "k6",
    }
    all_ok = True
    for label, key in checks.items():
        all_ok &= st.checkbox(label, key=key)
    if st.button("📝 Record compliance attestation", type="primary"):
        if all_ok:
            st.session_state["audit"].append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "applicant_id": "—", "name": "COMPLIANCE ATTESTATION",
                "decision": "Attested", "score": "—", "grade": "—", "pd": "—", "ecl": "—"})
            st.success("Attestation recorded in the audit trail.")
        else:
            st.warning("All items must be checked before attesting.")

    st.markdown("##### Audit trail (this session)")
    audit = st.session_state.get("audit", [])
    if audit:
        st.dataframe(pd.DataFrame(audit), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download audit trail (JSON)",
                           json.dumps(audit, indent=2, default=str),
                           file_name="audit_trail.json", mime="application/json")
        if st.button("🗑️ Clear audit trail"):
            st.session_state["audit"] = []
            st.rerun()
    else:
        st.caption("No decisions recorded yet. Run an assessment or batch scoring.")

def page_reports():
    hero("📄 Reports & Export", "Generate and download decision, batch, portfolio and audit reports.")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("##### Portfolio risk report")
        book = st.session_state["book_df"]
        if book is None:
            st.caption("Load a loan book first.")
        else:
            df = portfolio_analytics(book)
            exp, ecl = df["current_balance"].sum(), df["ecl"].sum()
            lines = ["# Portfolio Risk Report",
                     f"_Generated: {datetime.now():%Y-%m-%d %H:%M}_", "",
                     "## Key figures",
                     f"- Outstanding exposure: {fmt_money(exp)}",
                     f"- Total ECL: {fmt_money(ecl)} ({ecl / exp:.2%} of exposure)",
                     f"- Delinquent exposure (DPD>0): "
                     f"{fmt_money(df.loc[df['dpd'] > 0, 'current_balance'].sum())}", "",
                     "## ECL by bucket"]
            for b, g in df.groupby("status"):
                lines.append(f"- {b}: {fmt_money(g['ecl'].sum())}")
            lines += ["", "## Top 10 accounts by ECL", "",
                      "| Loan | Borrower | Product | Balance | DPD | ECL |", "|---|---|---|---|---|---|"]
            for _, r in df.nlargest(10, "ecl").iterrows():
                lines.append(f"| {r['loan_id']} | {r['borrower']} | {r['product']} | "
                             f"{r['current_balance']:,.0f} | {r['dpd']} | {r['ecl']:,.0f} |")
            md = "\n".join(lines)
            st.code("\n".join(md.splitlines()[:26]) + "\n…", language="markdown")
            st.download_button("⬇️ Download portfolio report (Markdown)", md,
                               file_name="portfolio_risk_report.md", mime="text/markdown")

    with c2:
        st.markdown("##### Batch scoring export")
        rows = st.session_state.get("batch_results")
        if rows:
            out = pd.DataFrame([{"applicant_id": r["applicant_id"], "name": r["full_name"],
                                 "decision": r["decision"], "score": r["score"],
                                 "grade": r["grade"], "pd": r["pd"], "lgd": r["lgd"],
                                 "dti": r["dti"], "ltv": r["ltv"], "ead": r["ead"],
                                 "ecl": r["ecl"], "rate": r["rate"]} for r in rows])
            st.dataframe(out.head(10), use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download batch decisions (CSV)",
                               out.to_csv(index=False).encode("utf-8"),
                               file_name="batch_decisions.csv", mime="text/csv")
        else:
            st.caption("Run Batch Scoring to enable this export.")

        st.markdown("##### Audit trail export")
        audit = st.session_state.get("audit", [])
        st.caption(f"{len(audit)} entries this session.")
        if audit:
            st.download_button("⬇️ Download audit trail (JSON)",
                               json.dumps(audit, indent=2, default=str),
                               file_name="audit_trail.json", mime="application/json")

# ==================================================== 13. MAIN ==============
def main():
    apply_css()
    st.session_state.setdefault("apps_df", None)
    st.session_state.setdefault("book_df", None)
    st.session_state.setdefault("policy", dict(DEFAULT_POLICY))
    st.session_state.setdefault("audit", [])
    st.session_state.setdefault("bureau_cache", {})
    st.session_state.setdefault("form_bureau", None)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("batch_results", None)

    with st.sidebar:
        st.markdown("<div class='hero' style='padding:16px 18px'><h1 style='font-size:1.15rem'>🏦 CreditRisk AI</h1>"
                    "<p style='font-size:.78rem'>Loan Management & Credit Risk Agent</p></div>",
                    unsafe_allow_html=True)
        page = st.radio("Navigation",
                        ["🏠 Overview", "📥 Data Import", "🧾 New Application",
                         "📊 Batch Scoring", "📈 Portfolio Dashboard",
                         "🛡️ Policy & Compliance", "📄 Reports & Export"],
                        key="nav", label_visibility="collapsed")
        st.divider()
        n_apps = 0 if st.session_state["apps_df"] is None else len(st.session_state["apps_df"])
        n_book = 0 if st.session_state["book_df"] is None else len(st.session_state["book_df"])
        st.markdown(f"<div class='card' style='padding:10px 14px'>"
                    f"<div class='small'>SESSION STATUS</div>"
                    f"<div style='font-size:.9rem'>🟢 Agent online</div>"
                    f"<div class='small'>Applications: <b>{n_apps}</b> · Loans: <b>{n_book}</b> · "
                    f"Audit entries: <b>{len(st.session_state['audit'])}</b></div></div>",
                    unsafe_allow_html=True)
        st.caption(f"v{APP_VERSION} • Synthetic data only")

    {"🏠 Overview": page_overview, "📥 Data Import": page_import,
     "🧾 New Application": page_application, "📊 Batch Scoring": page_batch,
     "📈 Portfolio Dashboard": page_portfolio, "🛡️ Policy & Compliance": page_compliance,
     "📄 Reports & Export": page_reports}[page]()

main()