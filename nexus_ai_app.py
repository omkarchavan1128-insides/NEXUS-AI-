"""
NEXUS AI — Data Intelligence Platform
A dark, app-style AI/ML web application built with Streamlit.

INSTALL:
    py -m pip install streamlit pandas numpy scikit-learn plotly

RUN:
    py -m streamlit run nexus_ai_app.py

FEATURES:
- Built-in customer churn demo dataset
- Upload your own CSV
- Dataset overview, missing values and interactive charts
- Train classification models (Random Forest, Logistic Regression,
  Decision Tree, Gradient Boosting)
- Confusion matrix, classification report, feature importance
- Single-row prediction form
- Download predictions, model metrics and cleaned dataset

Note: The ML workspace is a classification workflow. Choose a target
column containing categories/classes (for example Yes/No, 0/1, A/B).
"""

import io
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ----------------------------- PAGE CONFIG -------------------------------
st.set_page_config(
    page_title="NEXUS AI | Data Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------- THEME -------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #080D19;
        --panel: #111A2B;
        --panel2: #17243A;
        --line: rgba(148, 163, 184, .15);
        --text: #F2F6FF;
        --muted: #91A0B8;
        --cyan: #38D9E8;
        --purple: #A78BFA;
        --green: #4ADEB5;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 80% 0%, rgba(61, 89, 170, .13), transparent 28%),
          linear-gradient(135deg, #080D19 0%, #0B1221 55%, #080D19 100%);
        color: var(--text);
    }
    [data-testid="stHeader"] { background: rgba(8,13,25,.82); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10192A 0%, #0C1423 100%);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: #DCE6F7; }
    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -.5px;
        color: #F5F8FF !important;
    }
    p, label, .stMarkdown { color: #C2CDE0; }
    .hero {
        padding: 26px 28px;
        border: 1px solid rgba(56,217,232,.2);
        border-radius: 20px;
        background: linear-gradient(115deg, rgba(25,43,69,.96), rgba(19,26,48,.96));
        box-shadow: 0 18px 50px rgba(0,0,0,.18);
        margin-bottom: 22px;
        position: relative;
        overflow: hidden;
    }
    .hero:after {
        content: "";
        position: absolute;
        width: 260px; height: 260px;
        right: -90px; top: -150px;
        border-radius: 50%;
        background: rgba(56,217,232,.12);
        filter: blur(10px);
    }
    .brand {
        color: #38D9E8;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 13px;
        font-weight: 700;
        letter-spacing: 3px;
    }
    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(27px, 4vw, 39px);
        font-weight: 700;
        color: white;
        margin: 8px 0 5px 0;
    }
    .hero-sub { color: #AAB8CF; font-size: 14px; }
    .eyebrow {
        color: #38D9E8;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1.8px;
        margin-bottom: 8px;
    }
    .metric-card {
        background: linear-gradient(145deg, #152239, #101929);
        border: 1px solid rgba(148,163,184,.14);
        border-radius: 16px;
        padding: 17px 18px;
        min-height: 112px;
    }
    .metric-label { color: #91A0B8; font-size: 11px; font-weight: 700; letter-spacing: 1px; }
    .metric-value {
        color: #F4F7FF;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 27px;
        font-weight: 700;
        margin-top: 7px;
    }
    .metric-note { color: #8191AB; font-size: 11px; margin-top: 2px; }
    .section-card {
        background: rgba(17,26,43,.82);
        border: 1px solid rgba(148,163,184,.13);
        border-radius: 16px;
        padding: 18px 20px;
        margin-bottom: 14px;
    }
    .section-title {
        color: #F4F7FF;
        font-family: 'Space Grotesk', sans-serif;
        font-weight: 600;
        font-size: 17px;
        margin-bottom: 3px;
    }
    .section-caption { color: #91A0B8; font-size: 12px; margin-bottom: 12px; }
    div.stButton > button, div.stDownloadButton > button {
        border: 1px solid rgba(56,217,232,.38);
        border-radius: 10px;
        background: linear-gradient(100deg, #27BFD0, #4B9DEB);
        color: #06111D;
        font-weight: 700;
        min-height: 42px;
        transition: .2s ease;
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        border-color: #8AF4FF;
        color: #06111D;
        box-shadow: 0 0 22px rgba(56,217,232,.22);
        transform: translateY(-1px);
    }
    .stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] > div,
    .stMultiSelect div[data-baseweb="select"] > div {
        background: #111D30 !important;
        color: #F4F7FF !important;
        border-color: rgba(148,163,184,.22) !important;
        border-radius: 9px !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid rgba(148,163,184,.15);
        border-radius: 12px;
        overflow: hidden;
    }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        background: #121D30;
        border-radius: 9px 9px 0 0;
        color: #AAB8CF;
        padding: 9px 16px;
    }
    .stTabs [aria-selected="true"] {
        background: #1B3049 !important;
        color: #38D9E8 !important;
    }
    hr { border-color: rgba(148,163,184,.14); }
    .status-dot { color: #4ADEB5; font-size: 12px; font-weight: 700; }
    .small-muted { color: #8191AB; font-size: 11px; }
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------- DEMO DATA ---------------------------------
def create_demo_data(rows=1000, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 76, rows)
    tenure = rng.integers(1, 73, rows)
    monthly = np.round(rng.normal(72, 22, rows).clip(18, 160), 2)
    tickets = rng.poisson(1.2, rows)
    contract = rng.choice(
        ["Monthly", "One year", "Two year"], rows, p=[0.55, 0.27, 0.18]
    )
    internet = rng.choice(["Fiber", "DSL", "No"], rows, p=[0.52, 0.38, 0.10])
    payment = rng.choice(
        ["Card", "Bank transfer", "UPI", "Cash"], rows
    )
    score = (
        -1.7
        + (contract == "Monthly") * 1.15
        + (internet == "Fiber") * 0.35
        + (tenure < 12) * 1.0
        + (monthly > 95) * 0.55
        + (tickets >= 3) * 0.75
        + (age < 25) * 0.25
    )
    probability = 1 / (1 + np.exp(-score))
    churn = np.where(rng.random(rows) < probability, "Yes", "No")
    return pd.DataFrame({
        "Age": age,
        "TenureMonths": tenure,
        "MonthlySpend": monthly,
        "SupportTickets": tickets,
        "Contract": contract,
        "Internet": internet,
        "PaymentMethod": payment,
        "Churn": churn,
    })


# ----------------------------- SESSION STATE -----------------------------
if "data" not in st.session_state:
    st.session_state.data = create_demo_data()
if "source_name" not in st.session_state:
    st.session_state.source_name = "Built-in customer churn demo"
if "model_bundle" not in st.session_state:
    st.session_state.model_bundle = None
if "metrics" not in st.session_state:
    st.session_state.metrics = None
if "predictions" not in st.session_state:
    st.session_state.predictions = None
if "target" not in st.session_state:
    st.session_state.target = "Churn"


def chart_layout(fig, height=330):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#B8C6DA", family="DM Sans"),
        margin=dict(l=18, r=18, t=35, b=18),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)"),
        yaxis=dict(gridcolor="rgba(148,163,184,.10)", zerolinecolor="rgba(148,163,184,.10)"),
    )
    return fig


def metric_card(label, value, note, accent="#38D9E8"):
    st.markdown(
        f"""
        <div class="metric-card" style="border-top:2px solid {accent}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_hero():
    st.markdown(
        """
        <div class="hero">
            <div class="brand">✦ NEXUS AI / DATA INTELLIGENCE</div>
            <div class="hero-title">Turn data into decisions.</div>
            <div class="hero-sub">
                Explore datasets, train machine-learning models and uncover
                meaningful insights in one intelligent workspace.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def reset_model():
    st.session_state.model_bundle = None
    st.session_state.metrics = None
    st.session_state.predictions = None


# ----------------------------- SIDEBAR ------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 4px 18px 4px">
            <div style="font-size:27px;font-weight:700;font-family:Space Grotesk;color:#F4F7FF">
                <span style="color:#38D9E8">✦</span> NEXUS AI
            </div>
            <div style="font-size:10px;letter-spacing:2px;color:#8191AB">
                DATA INTELLIGENCE PLATFORM
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="eyebrow">WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Overview", "Data Explorer", "ML Studio", "Prediction Lab", "Reports"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown('<div class="eyebrow">DATA SOURCE</div>', unsafe_allow_html=True)
    st.caption(st.session_state.source_name)
    uploaded = st.file_uploader("Upload a CSV dataset", type=["csv"])
    if uploaded is not None:
        try:
            uploaded_df = pd.read_csv(uploaded)
            if uploaded_df.empty or len(uploaded_df.columns) < 2:
                st.error("CSV must contain data and at least two columns.")
            elif st.session_state.get("uploaded_name") != uploaded.name:
                st.session_state.data = uploaded_df
                st.session_state.source_name = uploaded.name
                st.session_state.uploaded_name = uploaded.name
                st.session_state.target = str(uploaded_df.columns[-1])
                reset_model()
                st.success("Dataset loaded. Select its target in ML Studio.")
        except Exception as exc:
            st.error(f"Could not read CSV: {exc}")

    if st.button("↻ Restore demo dataset", use_container_width=True):
        st.session_state.data = create_demo_data()
        st.session_state.source_name = "Built-in customer churn demo"
        st.session_state.target = "Churn"
        st.session_state.uploaded_name = None
        reset_model()
        st.rerun()

    st.markdown("---")
    st.markdown(
        '<div class="status-dot">● SYSTEM ONLINE</div>'
        '<div class="small-muted">NEXUS AI • Python ML Engine</div>',
        unsafe_allow_html=True,
    )


df = st.session_state.data
target = st.session_state.target

# ----------------------------- OVERVIEW ----------------------------------
if page == "Overview":
    show_hero()
    st.markdown("### Command Center")
    st.caption("A quick snapshot of your active dataset and machine-learning workspace.")

    rows, cols = df.shape
    missing = int(df.isna().sum().sum())
    duplicate = int(df.duplicated().sum())
    target_rate = "—"
    if target in df.columns:
        counts = df[target].astype(str).value_counts(normalize=True)
        target_rate = f"{counts.iloc[0]:.1%}" if len(counts) else "—"
    accuracy = (
        f"{st.session_state.metrics['accuracy']:.1%}"
        if st.session_state.metrics else "Not trained"
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("TOTAL RECORDS", f"{rows:,}", "Rows in active dataset")
    with c2:
        metric_card("DATA FEATURES", f"{cols:,}", "Columns available", "#A78BFA")
    with c3:
        metric_card("MISSING VALUES", f"{missing:,}", "Cells requiring attention", "#FFB86B")
    with c4:
        metric_card("MODEL ACCURACY", accuracy, "Test-set score", "#4ADEB5")

    st.write("")
    left, right = st.columns([1.15, 0.85])
    with left:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Dataset distribution</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">Records across target categories</div>', unsafe_allow_html=True)
        if target in df.columns:
            counts_df = df[target].astype(str).value_counts().rename_axis("Class").reset_index(name="Records")
            fig = px.pie(
                counts_df, names="Class", values="Records", hole=.62,
                color_discrete_sequence=["#38D9E8", "#A78BFA", "#FFB86B", "#4ADEB5", "#F472B6"],
            )
            fig.update_traces(textposition="outside", textinfo="label+percent")
            st.plotly_chart(chart_layout(fig, 330), use_container_width=True)
        else:
            st.info("Choose a target column in ML Studio to view class distribution.")
        st.markdown("</div>", unsafe_allow_html=True)
    with right:
        st.markdown('<div class="section-card">', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Data quality</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-caption">A quick health check of your dataset</div>', unsafe_allow_html=True)
        quality = pd.DataFrame({
            "Check": ["Missing cells", "Duplicate rows", "Complete cells"],
            "Count": [missing, duplicate, int(df.size - missing)],
        })
        fig = px.bar(
            quality, x="Count", y="Check", orientation="h", text="Count",
            color="Check", color_discrete_sequence=["#38D9E8", "#A78BFA", "#4ADEB5"],
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(chart_layout(fig, 330), use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("### Recent data preview")
    st.dataframe(df.head(8), use_container_width=True, hide_index=True)
    st.caption(f"Active source: {st.session_state.source_name}  •  {datetime.now().strftime('%d %b %Y, %I:%M %p')}")


# ----------------------------- DATA EXPLORER ------------------------------
elif page == "Data Explorer":
    show_hero()
    st.markdown("### Data Explorer")
    st.caption("Inspect rows, understand column types and identify data-quality issues.")

    c1, c2, c3 = st.columns(3)
    with c1:
        metric_card("ROWS", f"{len(df):,}", "Dataset observations")
    with c2:
        metric_card("COLUMNS", str(len(df.columns)), "Available variables", "#A78BFA")
    with c3:
        metric_card("DUPLICATES", f"{df.duplicated().sum():,}", "Repeated rows", "#FFB86B")

    tab1, tab2, tab3 = st.tabs(["Data preview", "Column profile", "Visual analysis"])
    with tab1:
        st.markdown("#### Dataset records")
        search_text = st.text_input("Search within displayed data", placeholder="Type a value to filter rows...")
        display_df = df.copy()
        if search_text:
            mask = display_df.astype(str).apply(
                lambda col: col.str.contains(search_text, case=False, na=False)
            ).any(axis=1)
            display_df = display_df[mask]
        st.dataframe(display_df, use_container_width=True, height=420)
        st.caption(f"Showing {len(display_df):,} matching records.")
        st.download_button(
            "⬇ Download active dataset",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="nexus_dataset.csv",
            mime="text/csv",
        )

    with tab2:
        profile = pd.DataFrame({
            "Column": df.columns,
            "Data type": [str(df[c].dtype) for c in df.columns],
            "Non-null": [int(df[c].notna().sum()) for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
            "Unique values": [int(df[c].nunique(dropna=True)) for c in df.columns],
        })
        st.dataframe(profile, use_container_width=True, hide_index=True)
        st.markdown("#### Numeric summary")
        numeric = df.select_dtypes(include=np.number)
        if not numeric.empty:
            st.dataframe(numeric.describe().T, use_container_width=True)
        else:
            st.info("No numeric columns found.")

    with tab3:
        numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
        if numeric_cols:
            selected_col = st.selectbox("Choose a numeric column", numeric_cols)
            fig = px.histogram(
                df, x=selected_col, nbins=30, marginal="box",
                color_discrete_sequence=["#38D9E8"],
                title=f"Distribution of {selected_col}",
            )
            st.plotly_chart(chart_layout(fig, 390), use_container_width=True)
        else:
            st.info("Upload a dataset with numeric columns to explore distributions.")
        categorical_cols = df.select_dtypes(exclude=np.number).columns.tolist()
        if categorical_cols:
            selected_cat = st.selectbox("Choose a category column", categorical_cols)
            cat_counts = df[selected_cat].astype(str).value_counts().head(15).reset_index()
            cat_counts.columns = [selected_cat, "Records"]
            fig = px.bar(cat_counts, x=selected_cat, y="Records",
                         color_discrete_sequence=["#A78BFA"])
            st.plotly_chart(chart_layout(fig, 330), use_container_width=True)


# ----------------------------- ML STUDIO ---------------------------------
elif page == "ML Studio":
    show_hero()
    st.markdown("### Machine Learning Studio")
    st.caption("Configure a classification experiment, train a model and evaluate its performance.")

    if len(df) < 10:
        st.error("Please use a dataset with at least 10 rows.")
        st.stop()

    target_col = st.selectbox(
        "Select the target column (what you want to predict)",
        options=list(df.columns),
        index=list(df.columns).index(target) if target in df.columns else len(df.columns)-1,
        help="For example, select Churn if you want to predict whether a customer leaves.",
    )
    st.session_state.target = target_col

    available_models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=220, max_depth=12, min_samples_leaf=2,
            class_weight="balanced", random_state=42,
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced",
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, class_weight="balanced", random_state=42,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, learning_rate=0.06, max_depth=3, random_state=42,
        ),
    }
    a, b, c = st.columns([1.2, 1, 1])
    with a:
        model_name = st.selectbox("Algorithm", list(available_models.keys()))
    with b:
        test_size = st.slider("Test data (%)", 15, 40, 25, 5)
    with c:
        random_seed = st.number_input("Random seed", min_value=1, max_value=9999, value=42)

    st.info("Classification mode: the target should contain classes such as Yes/No, 0/1 or Low/Medium/High.")

    if st.button("⚡ TRAIN MACHINE LEARNING MODEL", use_container_width=True):
        try:
            work = df.dropna(subset=[target_col]).copy()
            X = work.drop(columns=[target_col])
            y = work[target_col].astype(str)
            if X.shape[1] == 0:
                raise ValueError("The dataset needs at least one feature column.")
            if y.nunique() < 2:
                raise ValueError("The target column must contain at least two different classes.")
            if y.nunique() > 30:
                st.warning("Your target has more than 30 unique classes. Check that you selected the correct target.")
            if y.value_counts().min() < 2:
                raise ValueError("Every target class needs at least two records.")

            numeric_features = X.select_dtypes(include=np.number).columns.tolist()
            categorical_features = [col for col in X.columns if col not in numeric_features]

            numeric_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            categorical_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ])
            transformers = []
            if numeric_features:
                transformers.append(("numeric", numeric_pipeline, numeric_features))
            if categorical_features:
                transformers.append(("categorical", categorical_pipeline, categorical_features))
            preprocessor = ColumnTransformer(transformers=transformers)

            model = Pipeline([
                ("preprocessor", preprocessor),
                ("classifier", available_models[model_name]),
            ])

            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size / 100,
                random_state=int(random_seed),
                stratify=y,
            )
            with st.spinner("Training model and evaluating test data..."):
                model.fit(X_train, y_train)
                predicted = model.predict(X_test)

            metrics = {
                "accuracy": accuracy_score(y_test, predicted),
                "precision": precision_score(y_test, predicted, average="weighted", zero_division=0),
                "recall": recall_score(y_test, predicted, average="weighted", zero_division=0),
                "f1": f1_score(y_test, predicted, average="weighted", zero_division=0),
            }
            labels = list(model.named_steps["classifier"].classes_)
            matrix = confusion_matrix(y_test, predicted, labels=labels)
            report = classification_report(y_test, predicted, zero_division=0)

            st.session_state.model_bundle = {
                "model": model,
                "features": list(X.columns),
                "target": target_col,
                "labels": labels,
                "model_name": model_name,
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
            }
            st.session_state.metrics = metrics
            st.session_state.predictions = pd.DataFrame({
                "Actual": y_test.reset_index(drop=True),
                "Predicted": pd.Series(predicted).reset_index(drop=True),
            })
            st.session_state.confusion = matrix
            st.session_state.classification_report = report
            st.session_state.y_test = y_test.reset_index(drop=True)
            st.session_state.y_pred = pd.Series(predicted).reset_index(drop=True)
            st.success(f"{model_name} trained successfully.")
        except Exception as exc:
            st.error(f"Model training failed: {exc}")
            st.caption("Check that your target column is categorical and that each class has at least two records.")

    if st.session_state.model_bundle is not None:
        bundle = st.session_state.model_bundle
        metrics = st.session_state.metrics
        st.markdown("---")
        st.markdown("#### Model performance")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            metric_card("ACCURACY", f"{metrics['accuracy']:.1%}", "Correct predictions", "#38D9E8")
        with m2:
            metric_card("PRECISION", f"{metrics['precision']:.1%}", "Weighted precision", "#A78BFA")
        with m3:
            metric_card("RECALL", f"{metrics['recall']:.1%}", "Weighted recall", "#4ADEB5")
        with m4:
            metric_card("F1 SCORE", f"{metrics['f1']:.1%}", "Weighted F1 score", "#FFB86B")

        left, right = st.columns(2)
        with left:
            st.markdown('<div class="section-title">Confusion matrix</div>', unsafe_allow_html=True)
            fig = px.imshow(
                st.session_state.confusion,
                x=bundle["labels"], y=bundle["labels"],
                text_auto=True, color_continuous_scale="Teal",
                labels=dict(x="Predicted", y="Actual", color="Records"),
            )
            st.plotly_chart(chart_layout(fig, 380), use_container_width=True)
        with right:
            st.markdown('<div class="section-title">Feature importance</div>', unsafe_allow_html=True)
            try:
                fitted_pre = bundle["model"].named_steps["preprocessor"]
                fitted_clf = bundle["model"].named_steps["classifier"]
                importances = fitted_clf.feature_importances_
                names = fitted_pre.get_feature_names_out()
                importance_df = pd.DataFrame({"Feature": names, "Importance": importances})
                importance_df["Feature"] = importance_df["Feature"].str.replace(
                    "numeric__", "", regex=False
                ).str.replace("categorical__", "", regex=False)
                importance_df = importance_df.nlargest(12, "Importance").sort_values("Importance")
                fig = px.bar(
                    importance_df, x="Importance", y="Feature", orientation="h",
                    color="Importance", color_continuous_scale=["#344B76", "#38D9E8"],
                )
                fig.update_layout(coloraxis_showscale=False)
                st.plotly_chart(chart_layout(fig, 380), use_container_width=True)
            except Exception:
                st.info("Feature importance is not available for this algorithm.")
        with st.expander("View detailed classification report"):
            st.code(st.session_state.classification_report)
        st.download_button(
            "⬇ Download test predictions",
            data=st.session_state.predictions.to_csv(index=False).encode("utf-8"),
            file_name="nexus_test_predictions.csv",
            mime="text/csv",
        )
    else:
        st.markdown(
            '<div class="section-card"><div class="section-title">Your ML workspace is ready</div>'
            '<div class="section-caption">Choose a target and algorithm, then train your first model.</div></div>',
            unsafe_allow_html=True,
        )


# ----------------------------- PREDICTION LAB -----------------------------
elif page == "Prediction Lab":
    show_hero()
    st.markdown("### Prediction Lab")
    st.caption("Use your trained model to estimate the class for a new record.")

    bundle = st.session_state.model_bundle
    if bundle is None:
        st.warning("No trained model found. Go to ML Studio and train a model first.")
        st.stop()

    st.markdown(
        f'<div class="section-card"><div class="section-title">Active model: {bundle["model_name"]}</div>'
        f'<div class="section-caption">Target: {bundle["target"]} • Enter values for the model input features.</div></div>',
        unsafe_allow_html=True,
    )
    source = df.drop(columns=[bundle["target"]], errors="ignore")
    form_cols = st.columns(2)
    new_record = {}
    for i, feature in enumerate(bundle["features"]):
        with form_cols[i % 2]:
            series = source[feature]
            if feature in bundle["numeric_features"]:
                numeric_series = pd.to_numeric(series, errors="coerce")
                default_value = float(numeric_series.median()) if numeric_series.notna().any() else 0.0
                new_record[feature] = st.number_input(
                    feature, value=default_value, key=f"predict_{feature}"
                )
            else:
                choices = series.dropna().astype(str).value_counts().index.tolist()
                if not choices:
                    choices = ["Unknown"]
                new_record[feature] = st.selectbox(
                    feature, choices, key=f"predict_{feature}"
                )

    if st.button("✦ GENERATE PREDICTION", use_container_width=True):
        try:
            input_df = pd.DataFrame([new_record], columns=bundle["features"])
            model = bundle["model"]
            prediction = str(model.predict(input_df)[0])
            probability = None
            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_df)[0]
                class_names = list(model.named_steps["classifier"].classes_)
                probability = float(probabilities[class_names.index(prediction)])
            st.session_state.last_prediction = {
                "prediction": prediction,
                "probability": probability,
                "input": new_record,
            }
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        st.markdown("---")
        st.markdown("#### Prediction result")
        is_positive = result["prediction"].lower() in ["yes", "true", "1", "churn", "high", "positive"]
        color = "#FFB86B" if is_positive else "#4ADEB5"
        confidence = f"{result['probability']:.1%}" if result["probability"] is not None else "Not available"
        st.markdown(
            f"""
            <div class="section-card" style="border-left:4px solid {color}">
                <div class="eyebrow">MODEL OUTPUT</div>
                <div style="font-family:Space Grotesk;font-size:34px;font-weight:700;color:{color}">
                    {result['prediction'].upper()}
                </div>
                <div style="color:#AAB8CF;font-size:13px;margin-top:6px">
                    Model confidence for this predicted class: <b style="color:#F4F7FF">{confidence}</b>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("A machine-learning prediction is an estimate based on the training data, not a guarantee.")


# ----------------------------- REPORTS ------------------------------------
elif page == "Reports":
    show_hero()
    st.markdown("### Reports & Exports")
    st.caption("Download your dataset, model evaluation and prediction results.")

    st.markdown("#### Dataset export")
    st.download_button(
        "⬇ Download dataset as CSV",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="nexus_dataset_export.csv",
        mime="text/csv",
        use_container_width=True,
    )

    if st.session_state.metrics is not None:
        st.markdown("---")
        st.markdown("#### Model evaluation")
        report_data = pd.DataFrame(
            [{"Metric": key.title(), "Score": value}
             for key, value in st.session_state.metrics.items()]
        )
        st.dataframe(report_data, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇ Download model metrics",
            data=report_data.to_csv(index=False).encode("utf-8"),
            file_name="nexus_model_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )
        if st.session_state.predictions is not None:
            st.download_button(
                "⬇ Download predictions",
                data=st.session_state.predictions.to_csv(index=False).encode("utf-8"),
                file_name="nexus_predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )
        st.code(st.session_state.classification_report)
    else:
        st.info("Train a model in ML Studio to unlock model reports and prediction exports.")

# ----------------------------- FOOTER ------------------------------------
st.markdown("---")
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;
                color:#71819A;font-size:11px;padding:2px 4px 12px 4px">
        <span>✦ NEXUS AI • DATA INTELLIGENCE PLATFORM</span>
        <span>Built with Python · Streamlit · Scikit-learn · Plotly</span>
    </div>
    """,
    unsafe_allow_html=True,
)
