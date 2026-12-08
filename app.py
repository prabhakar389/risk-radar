import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

st.set_page_config(page_title="Campus Risk Radar", page_icon="🎓", layout="wide")

FEATURES = ["attendance", "study_hours", "cgpa", "mock_score"]


# ---------- Data ----------
@st.cache_data
def make_sample_data(n=300):
    """Practice data, same logic as the notebook."""
    rng = np.random.default_rng(42)
    df = pd.DataFrame({
        "student_id": [f"S{i:03d}" for i in range(1, n + 1)],
        "attendance": rng.normal(78, 12, n).clip(40, 100).round(1),
        "study_hours": rng.normal(3, 1.3, n).clip(0, 8).round(1),
        "cgpa": rng.normal(7.0, 1.0, n).clip(4, 10).round(2),
    })
    df["mock_score"] = (30 + 5 * df.study_hours + 4 * df.cgpa
                        + rng.normal(0, 8, n)).clip(0, 100).round(1)
    pass_sig = 0.05*df.attendance + 0.35*df.study_hours + 0.5*df.cgpa + 0.04*df.mock_score
    place_sig = 0.9*df.cgpa + 0.05*df.mock_score + 0.2*df.study_hours
    df["passed"] = (pass_sig + rng.normal(0, 0.8, n) > pass_sig.median()).astype(int)
    df["placed"] = (place_sig + rng.normal(0, 0.8, n) > place_sig.quantile(0.55)).astype(int)
    return df


@st.cache_resource
def train_models(df):
    """Train pass and placement models, return them with train/test accuracy."""
    X = df[FEATURES]
    results = {}
    for target in ["passed", "placed"]:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, df[target], test_size=0.25, random_state=42)
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(X_tr, y_tr)
        results[target] = (model, model.score(X_tr, y_tr), model.score(X_te, y_te))
    return results


# ---------- Sidebar ----------
st.sidebar.title("⚙️ Settings")
uploaded = st.sidebar.file_uploader("Upload your own CSV (optional)", type="csv")
st.sidebar.caption("Needed columns: attendance, study_hours, cgpa, mock_score, "
                   "passed (0/1), placed (0/1). Optional: student_id")

df = make_sample_data()
using_sample = True
if uploaded is not None:
    try:
        up = pd.read_csv(uploaded)
        missing = [c for c in FEATURES + ["passed", "placed"] if c not in up.columns]
        if missing:
            st.sidebar.error(f"Missing columns: {', '.join(missing)}")
        elif len(up) < 30:
            st.sidebar.error("Need at least 30 students.")
        else:
            df, using_sample = up.dropna(subset=FEATURES + ["passed", "placed"]).copy(), False
            if "student_id" not in df.columns:
                df.insert(0, "student_id", [f"S{i:03d}" for i in range(1, len(df) + 1)])
    except Exception as e:
        st.sidebar.error(f"Could not read file: {e}")

high_cut = st.sidebar.slider("High risk if pass probability below (%)", 10, 60, 40)
med_cut = st.sidebar.slider("Medium risk if below (%)", 50, 90, 70)

# ---------- Model + risk ----------
models = train_models(df)
pass_model, p_tr, p_te = models["passed"]
place_model, l_tr, l_te = models["placed"]

df = df.copy()
df["pass_prob"] = (pass_model.predict_proba(df[FEATURES])[:, 1] * 100).round(1)
df["place_prob"] = (place_model.predict_proba(df[FEATURES])[:, 1] * 100).round(1)
df["risk"] = pd.cut(df.pass_prob, [-1, high_cut, med_cut, 101],
                    labels=["High", "Medium", "Low"])

# ---------- Page ----------
st.title("🎓 Campus Placement & Exam Risk Radar")
if using_sample:
    st.info("Showing **practice data**. Upload a CSV in the sidebar to use real data.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Students", len(df))
c2.metric("High risk", int((df.risk == "High").sum()))
c3.metric("Avg pass probability", f"{df.pass_prob.mean():.1f}%")
c4.metric("Avg placement probability", f"{df.place_prob.mean():.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Dashboard", "🚨 At-risk students", "🔮 Predict one student", "🧪 Model check"])

with tab1:
    left, right = st.columns(2)
    with left:
        st.subheader("Students by risk level")
        counts = df.risk.value_counts().reindex(["High", "Medium", "Low"]).fillna(0)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(counts.index, counts.values, color=["#d62728", "#ffbf00", "#2ca02c"])
        st.pyplot(fig)
    with right:
        st.subheader("Pass rate by attendance")
        band = pd.cut(df.attendance, [0, 60, 75, 90, 100],
                      labels=["<60%", "60-75%", "75-90%", "90%+"])
        rate = (df.groupby(band, observed=True)["passed"].mean() * 100)
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(rate.index.astype(str), rate.values, color="steelblue")
        ax.set_ylabel("Pass rate (%)")
        st.pyplot(fig)

    st.subheader("CGPA vs mock score (colour = placement probability)")
    fig, ax = plt.subplots(figsize=(8, 4))
    sc = ax.scatter(df.cgpa, df.mock_score, c=df.place_prob, cmap="RdYlGn", alpha=0.8)
    ax.set_xlabel("CGPA"); ax.set_ylabel("Mock score")
    fig.colorbar(sc, label="Placement probability (%)")
    st.pyplot(fig)

    st.subheader("Mean vs Median")
    summary = pd.DataFrame({"Mean": df[FEATURES].mean(),
                            "Median": df[FEATURES].median()}).round(2)
    summary["Gap"] = (summary.Mean - summary.Median).round(2)
    st.dataframe(summary)

with tab2:
    st.subheader("Students who need help first")
    level = st.multiselect("Show risk levels", ["High", "Medium", "Low"], default=["High"])
    shown = df[df.risk.isin(level)].sort_values("pass_prob")
    st.write(f"{len(shown)} students")
    st.dataframe(shown[["student_id"] + FEATURES + ["pass_prob", "place_prob", "risk"]],
                 width="stretch")
    st.download_button("⬇️ Download full report (CSV)",
                       df.to_csv(index=False).encode(), "student_risk_report.csv")

with tab3:
    st.subheader("Enter a student's details")
    a, b = st.columns(2)
    att = a.slider("Attendance (%)", 0, 100, 75)
    hrs = a.slider("Study hours per day", 0.0, 10.0, 3.0, 0.5)
    cg = b.slider("CGPA", 0.0, 10.0, 7.0, 0.1)
    mock = b.slider("Mock score", 0, 100, 65)
    one = pd.DataFrame([[att, hrs, cg, mock]], columns=FEATURES)
    pp = pass_model.predict_proba(one)[0, 1] * 100
    lp = place_model.predict_proba(one)[0, 1] * 100
    x, y = st.columns(2)
    x.metric("Pass probability", f"{pp:.1f}%")
    y.metric("Placement probability", f"{lp:.1f}%")
    if pp < high_cut:
        st.error("🔴 High risk: needs support now.")
    elif pp < med_cut:
        st.warning("🟡 Medium risk: keep an eye on this student.")
    else:
        st.success("🟢 Low risk.")

with tab4:
    st.subheader("Overfitting check")
    st.write("If train accuracy is much higher than test accuracy, the model is "
             "memorizing instead of learning.")
    chk = pd.DataFrame({
        "Train accuracy": [f"{p_tr:.1%}", f"{l_tr:.1%}"],
        "Test accuracy": [f"{p_te:.1%}", f"{l_te:.1%}"],
        "Gap": [f"{p_tr - p_te:+.1%}", f"{l_tr - l_te:+.1%}"],
        "Verdict": ["Overfitting!" if p_tr - p_te > 0.10 else "Looks fine",
                    "Overfitting!" if l_tr - l_te > 0.10 else "Looks fine"],
    }, index=["Pass model", "Placement model"])
    st.table(chk)
    st.subheader("What drives passing?")
    coef = pd.Series(pass_model[-1].coef_[0], index=FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh(coef.index, coef.values, color="darkorange")
    st.pyplot(fig)
