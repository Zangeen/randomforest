import os
import pickle
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# --------------------------------
# PAGE CONFIGURATION & COLOR PALETTE
# --------------------------------
st.set_page_config(
    page_title="Random Forest Analytics & Training Studio",
    page_icon="🌲",
    layout="wide",
)

PALETTE = ["#FF4B4B", "#00C49A", "#6C5CE7", "#FDCB6E", "#0984E3", "#E84393"]

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #f8fafc 0%, #eef2ff 50%, #fdf2f8 100%);
    }
    .hero-title {
        font-size: 36px;
        font-weight: 800;
        background: linear-gradient(90deg, #6C5CE7, #0984E3, #E84393);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 4px;
    }
    .hero-sub {
        color: #475569;
        text-align: center;
        font-size: 15px;
        margin-bottom: 20px;
    }
    .section-banner {
        padding: 10px 16px;
        border-radius: 10px;
        background: white;
        border-left: 5px solid #6C5CE7;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        margin-bottom: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------
# OPTIONAL PRETRAINED MODEL LOADER
# --------------------------------
DEFAULT_MODEL_PATH = "random_forest_model.pkl"


@st.cache_resource
def load_saved_model(path: str):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


saved_model = load_saved_model(DEFAULT_MODEL_PATH)

# --------------------------------
# HEADER
# --------------------------------
st.markdown(
    '<div class="hero-title">🌲 Random Forest Dataset Explorer, Trainer & Visualizer</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="hero-sub">Upload a CSV dataset, inspect training & accuracy metrics, explore colorful charts, and test predictions</div>',
    unsafe_allow_html=True,
)

# --------------------------------
# SIDEBAR CONTROLS
# --------------------------------
st.sidebar.header("🎛️ Training & Chart Settings")

uploaded_file = st.sidebar.file_uploader("Upload CSV Dataset", type=["csv"])

test_size = st.sidebar.slider("Test Split Ratio", min_value=0.1, max_value=0.5, value=0.2, step=0.05)
n_estimators = st.sidebar.slider("Number of Trees (n_estimators)", min_value=10, max_value=300, value=100, step=10)
max_depth_option = st.sidebar.selectbox("Max Tree Depth", options=["None", 3, 5, 8, 12, 20], index=0)
max_depth = None if max_depth_option == "None" else int(max_depth_option)
random_state = st.sidebar.number_input("Random State", min_value=0, max_value=9999, value=42, step=1)

st.sidebar.markdown("---")
st.sidebar.subheader("📦 Pretrained Model Status")
if saved_model is not None:
    st.sidebar.success(f"Loaded `{DEFAULT_MODEL_PATH}` ({type(saved_model).__name__})")
    if hasattr(saved_model, "n_features_in_"):
        st.sidebar.caption(f"Expected features: {saved_model.n_features_in_}")
else:
    st.sidebar.info(f"No local `{DEFAULT_MODEL_PATH}` found. Train on your uploaded CSV below.")

# --------------------------------
# MAIN WORKFLOW
# --------------------------------
if uploaded_file is None:
    st.info("👈 Upload a **CSV file** from the sidebar to preview data, train/evaluate a Random Forest model, and view charts.")
    if saved_model is not None and hasattr(saved_model, "feature_importances_"):
        st.subheader("🌲 Saved Model Feature Importances")
        n_feat = getattr(saved_model, "n_features_in_", len(saved_model.feature_importances_))
        feat_names = list(getattr(saved_model, "feature_names_in_", [f"Feature {i+1}" for i in range(n_feat)]))
        imp_df = pd.DataFrame(
            {"Feature": feat_names[: len(saved_model.feature_importances_)], "Importance": saved_model.feature_importances_}
        ).sort_values("Importance", ascending=True)

        fig_saved = px.bar(
            imp_df,
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#0984E3", "#6C5CE7", "#E84393"],
            title="Saved Random Forest Feature Importances",
        )
        fig_saved.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_saved, use_container_width=True)
    st.stop()

# Load uploaded CSV
df = pd.read_csv(uploaded_file)

st.markdown('<div class="section-banner"><b>1. Dataset Preview & Target Selection</b></div>', unsafe_allow_html=True)
with st.expander("📄 View Uploaded Dataset & Summary", expanded=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")
    st.dataframe(df.head(15), use_container_width=True)

all_columns = list(df.columns)
if len(all_columns) < 2:
    st.error("Dataset needs at least 2 columns (features + target).")
    st.stop()

target_col = st.selectbox("Select Target Column (Class / Label to Predict)", options=all_columns, index=len(all_columns) - 1)
default_features = [col for col in all_columns if col != target_col]
selected_features = st.multiselect("Select Feature Columns", options=default_features, default=default_features)

if not selected_features:
    st.warning("Please select at least one feature column.")
    st.stop()

# Prepare clean numeric feature matrix and target
work_df = df[selected_features + [target_col]].dropna().copy()
if work_df.empty:
    st.error("No rows remain after dropping missing values in the selected columns.")
    st.stop()

X_raw = pd.get_dummies(work_df[selected_features], drop_first=False)
y_raw = work_df[target_col]

# --------------------------------
# TRAIN & EVALUATE MODEL
# --------------------------------
st.markdown('<div class="section-banner"><b>2. How the Model Is Trained & Accuracy Metrics</b></div>', unsafe_allow_html=True)

st.markdown(
    f"""
    **Training Pipeline:**
    1. **Data Split:** `{int((1 - test_size)*100)}%` Training set and `{int(test_size*100)}%` Testing set (`random_state={int(random_state)}`).
    2. **Preprocessing:** Missing rows dropped on selected columns; categorical features one-hot encoded via `pd.get_dummies`.
    3. **Estimator:** `RandomForestClassifier(n_estimators={n_estimators}, max_depth={max_depth}, random_state={int(random_state)})` — builds **{n_estimators}** decision trees on bootstrap samples and aggregates votes.
    """
)

stratify_arg = y_raw if y_raw.nunique() > 1 and y_raw.value_counts().min() >= 2 else None

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw,
        y_raw,
        test_size=test_size,
        random_state=int(random_state),
        stratify=stratify_arg,
    )
except ValueError:
    X_train, X_test, y_train, y_test = train_test_split(
        X_raw,
        y_raw,
        test_size=test_size,
        random_state=int(random_state),
    )

clf = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    random_state=int(random_state),
    n_jobs=-1,
)
clf.fit(X_train, y_train)

y_train_pred = clf.predict(X_train)
y_test_pred = clf.predict(X_test)

train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)
avg_mode = "binary" if y_raw.nunique() == 2 else "weighted"
precision_val = precision_score(y_test, y_test_pred, average=avg_mode, zero_division=0)
recall_val = recall_score(y_test, y_test_pred, average=avg_mode, zero_division=0)
f1_val = f1_score(y_test, y_test_pred, average=avg_mode, zero_division=0)

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Test Accuracy", f"{test_acc * 100:.2f}%")
m2.metric("Train Accuracy", f"{train_acc * 100:.2f}%")
m3.metric("Precision", f"{precision_val * 100:.2f}%")
m4.metric("Recall", f"{recall_val * 100:.2f}%")
m5.metric("F1 Score", f"{f1_val * 100:.2f}%")

with st.expander("📋 Classification Report (Test Set)"):
    st.text(classification_report(y_test, y_test_pred, zero_division=0))

# --------------------------------
# CHARTS & VISUALIZATIONS
# --------------------------------
st.markdown('<div class="section-banner"><b>3. Charts, Graphs & Pie Chart</b></div>', unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["🥧 Pie Chart (Target)", "📊 Feature Importance", "🔥 Confusion Matrix", "📈 Feature Graph"])

with tab1:
    target_counts = y_raw.value_counts().reset_index()
    target_counts.columns = [target_col, "Count"]
    fig_pie = px.pie(
        target_counts,
        names=target_col,
        values="Count",
        hole=0.35,
        color_discrete_sequence=PALETTE,
        title=f"Class Distribution Pie Chart — {target_col}",
    )
    fig_pie.update_traces(textposition="inside", textinfo="percent+label")
    fig_pie.update_layout(paper_bgcolor="white")
    st.plotly_chart(fig_pie, use_container_width=True)

with tab2:
    imp_df = pd.DataFrame(
        {"Feature": X_raw.columns, "Importance": clf.feature_importances_}
    ).sort_values("Importance", ascending=False).head(20)

    fig_imp = px.bar(
        imp_df.iloc[::-1],
        x="Importance",
        y="Feature",
        orientation="h",
        color="Feature",
        color_discrete_sequence=PALETTE,
        title="Top Feature Importances (Gini Decrease)",
    )
    fig_imp.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white")
    st.plotly_chart(fig_imp, use_container_width=True)

with tab3:
    labels = sorted(y_raw.unique(), key=str)
    cm = confusion_matrix(y_test, y_test_pred, labels=labels)
    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=[str(l) for l in labels],
            y=[str(l) for l in labels],
            colorscale=[[0.0, "#eef2ff"], [0.5, "#6C5CE7"], [1.0, "#FF4B4B"]],
            text=cm,
            texttemplate="%{text}",
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig_cm.update_layout(
        title="Confusion Matrix (Test Set)",
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class",
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    st.plotly_chart(fig_cm, use_container_width=True)

with tab4:
    numeric_cols = X_raw.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        g_col1, g_col2 = st.columns(2)
        with g_col1:
            x_axis_col = st.selectbox("Select X-Axis Feature", options=numeric_cols, index=0)
        with g_col2:
            y_axis_col = st.selectbox(
                "Select Y-Axis Feature",
                options=numeric_cols,
                index=1 if len(numeric_cols) > 1 else 0,
            )

        plot_df = work_df.copy()
        plot_df[target_col] = plot_df[target_col].astype(str)

        if x_axis_col in plot_df.columns and y_axis_col in plot_df.columns:
            fig_scatter = px.scatter(
                plot_df,
                x=x_axis_col,
                y=y_axis_col,
                color=target_col,
                color_discrete_sequence=PALETTE,
                title=f"{y_axis_col} vs {x_axis_col} by {target_col}",
            )
            fig_scatter.update_layout(plot_bgcolor="white", paper_bgcolor="white")
            st.plotly_chart(fig_scatter, use_container_width=True)

        fig_hist = px.histogram(
            plot_df,
            x=x_axis_col,
            color=target_col,
            barmode="overlay",
            opacity=0.72,
            color_discrete_sequence=PALETTE,
            title=f"Distribution of {x_axis_col} by {target_col}",
        )
        fig_hist.update_layout(plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_hist, use_container_width=True)
    else:
        st.info("No numeric feature columns available for scatter/histogram graphs.")

# --------------------------------
# INTERACTIVE SINGLE-ROW PREDICTION
# --------------------------------
st.markdown('<div class="section-banner"><b>4. Try a Live Prediction</b></div>', unsafe_allow_html=True)

with st.form("live_predict_form"):
    pred_inputs = {}
    form_cols = st.columns(3)
    for idx, col_name in enumerate(X_raw.columns):
        with form_cols[idx % 3]:
            col_median = float(X_raw[col_name].median()) if pd.api.types.is_numeric_dtype(X_raw[col_name]) else 0.0
            pred_inputs[col_name] = st.number_input(
                label=col_name,
                value=col_median,
                format="%.4f",
                key=f"pred_{idx}",
            )
    submitted = st.form_submit_button("🚀 Predict Class", use_container_width=True)

if submitted:
    sample_df = pd.DataFrame([pred_inputs], columns=X_raw.columns)
    pred_class = clf.predict(sample_df)[0]
    st.success(f"Predicted **{target_col}**: **{pred_class}**")
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(sample_df)[0]
        prob_df = pd.DataFrame({"Class": [str(c) for c in clf.classes_], "Probability": probs})
        fig_prob = px.bar(
            prob_df,
            x="Class",
            y="Probability",
            color="Class",
            color_discrete_sequence=PALETTE,
            title="Class Prediction Probabilities",
        )
        fig_prob.update_layout(showlegend=False, plot_bgcolor="white", paper_bgcolor="white")
        st.plotly_chart(fig_prob, use_container_width=True)