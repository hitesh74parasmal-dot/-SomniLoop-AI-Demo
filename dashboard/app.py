# ============================================================
# SOMNILOOP AI
# STEP 28 - FINAL INTEGRATED STREAMLIT DASHBOARD
#
# Includes:
# 1. Dashboard Overview
# 2. Sleep Stage Monitoring
# 3. Adaptive Sleep Stability
# 4. Transition Risk Prediction
# 5. Acoustic Decision Engine
# 6. EEG Feature Analysis
# 7. Model Performance Comparison
# 8. Walk-Forward Validation
# 9. Integration Status
#
# Supports:
# Step 25 integration
# Step 27.4 walk-forward integration
# Step 27.5 comparative validation
# ============================================================

import os
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


# ============================================================
# 1. PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)


# Step 25 files

STEP25_DATA = os.path.join(
    OUTPUT_DIR,
    "step25_integrated_results.csv"
)

STEP25_METRICS = os.path.join(
    OUTPUT_DIR,
    "step25_transition_metrics.csv"
)

STEP25_ACOUSTIC = os.path.join(
    OUTPUT_DIR,
    "step25_acoustic_summary.csv"
)

STEP25_REPORT = os.path.join(
    OUTPUT_DIR,
    "step25_integration_report.txt"
)

STEP25_CONFUSION = os.path.join(
    OUTPUT_DIR,
    "step25_transition_confusion_matrix.png"
)


# Step 24 model comparison

STEP24_COMPARISON = os.path.join(
    OUTPUT_DIR,
    "step24_model_comparison.csv"
)


# Step 27.4 files

STEP27_DATA = os.path.join(
    OUTPUT_DIR,
    "step27_4_walkforward_predictions.csv"
)

STEP27_METRICS = os.path.join(
    OUTPUT_DIR,
    "step27_4_transition_metrics.csv"
)

STEP27_ACOUSTIC = os.path.join(
    OUTPUT_DIR,
    "step27_4_acoustic_summary.csv"
)

STEP27_REPORT = os.path.join(
    OUTPUT_DIR,
    "step27_4_integration_report.txt"
)

STEP27_CONFUSION = os.path.join(
    OUTPUT_DIR,
    "step27_4_transition_confusion_matrix.png"
)

STEP27_HISTORY = os.path.join(
    OUTPUT_DIR,
    "step27_4_training_history.csv"
)


# Step 27.5 files

STEP275_REPORT = os.path.join(
    OUTPUT_DIR,
    "step27_5_validation_report.txt"
)

STEP275_COMPARISON = os.path.join(
    OUTPUT_DIR,
    "step27_5_model_comparison.csv"
)

STEP275_STAGE_ANALYSIS = os.path.join(
    OUTPUT_DIR,
    "step27_5_stage_decision_analysis.csv"
)

STEP275_CHECKS = os.path.join(
    OUTPUT_DIR,
    "step27_5_validation_checks.csv"
)

STEP275_CHART = os.path.join(
    OUTPUT_DIR,
    "step27_5_comparison_chart.png"
)

STEP275_ACOUSTIC_CHART = os.path.join(
    OUTPUT_DIR,
    "step27_5_acoustic_decision_chart.png"
)


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="SomniLoop AI",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 3. DASHBOARD DESIGN - BLACK THEME
# ============================================================

st.markdown("""
<style>

/* MAIN BACKGROUND */
.stApp {
    background: #000000 !important;
    color: #ffffff !important;
}

/* MAIN CONTENT */
.main .block-container {
    background: transparent !important;
}

/* HEADINGS */
h1, h2, h3, h4, h5, h6 {
    color: #ffffff !important;
}

/* GENERAL TEXT */
p, label, span {
    color: #ffffff;
}

/* METRIC CARDS */
[data-testid="stMetric"] {
    background: #111111 !important;
    border: 1px solid #333333;
    border-radius: 12px;
    padding: 18px;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: #ffffff !important;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background: #080808 !important;
    border-right: 1px solid #333333;
}

[data-testid="stSidebar"] * {
    color: #ffffff !important;
}

/* BUTTONS */
.stButton > button {
    background: #222222 !important;
    color: #ffffff !important;
    border: 1px solid #555555;
    border-radius: 8px;
}

.stButton > button:hover {
    background: #444444 !important;
    border: 1px solid #ffffff;
}

/* SELECT BOXES */
.stSelectbox div[data-baseweb="select"] > div {
    background: #151515 !important;
    color: #ffffff !important;
    border-color: #555555 !important;
}

/* INPUT FIELDS */
.stTextInput input,
.stNumberInput input {
    background: #151515 !important;
    color: #ffffff !important;
    border: 1px solid #444444 !important;
}

/* DATAFRAMES */
[data-testid="stDataFrame"] {
    background: #111111 !important;
}

/* ALERT BOXES */
[data-testid="stAlert"] {
    background: #151515 !important;
    border: 1px solid #444444;
    border-radius: 10px;
}

/* EXPANDERS */
[data-testid="stExpander"] {
    background: #111111 !important;
    border: 1px solid #444444;
    border-radius: 10px;
}

/* DIVIDERS */
hr {
    border-color: #444444 !important;
}

/* RADIO BUTTONS */
[data-testid="stRadio"] label {
    color: #ffffff !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 4. DATA LOADING
# ============================================================

@st.cache_data
def load_csv(path):

    if os.path.exists(path):

        try:

            return pd.read_csv(path)

        except Exception as error:

            return None

    return None


@st.cache_data
def load_text(path):

    if os.path.exists(path):

        try:

            with open(
                path,
                "r",
                encoding="utf-8"
            ) as file:

                return file.read()

        except Exception:

            return None

    return None


def file_exists(path):

    return os.path.exists(path)


# Load datasets

step25_data = load_csv(STEP25_DATA)

step27_data = load_csv(STEP27_DATA)

step25_metrics = load_csv(STEP25_METRICS)

step27_metrics = load_csv(STEP27_METRICS)

step25_acoustic = load_csv(STEP25_ACOUSTIC)

step27_acoustic = load_csv(STEP27_ACOUSTIC)

step24_comparison = load_csv(STEP24_COMPARISON)

step275_comparison = load_csv(STEP275_COMPARISON)

step275_stage_analysis = load_csv(
    STEP275_STAGE_ANALYSIS
)

step275_checks = load_csv(
    STEP275_CHECKS
)

step27_history = load_csv(
    STEP27_HISTORY
)


# Prefer the latest walk-forward dataset.

if step27_data is not None:

    data = step27_data

    active_dataset_name = "Step 27.4 Walk-Forward Dataset"

    active_step = "Step 27.4"

elif step25_data is not None:

    data = step25_data

    active_dataset_name = "Step 25 Integrated Dataset"

    active_step = "Step 25"

else:

    data = None

    active_dataset_name = "No dataset available"

    active_step = "Unavailable"


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates):

    if df is None:

        return None

    for candidate in candidates:

        if candidate in df.columns:

            return candidate

    return None


def numeric_column(df, column):

    if df is None or column is None:

        return None

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def display_dataframe(df):

    if df is not None and not df.empty:

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No data available.")


def metric_value(df, candidates):

    column = find_column(
        df,
        candidates
    )

    if column is None:

        return None

    values = numeric_column(
        df,
        column
    ).dropna()

    if len(values) == 0:

        return None

    return float(values.mean())


def show_image(path, caption):

    if file_exists(path):

        st.image(
            path,
            caption=caption,
            use_container_width=True
        )

    else:

        st.info(
            f"Image unavailable: {os.path.basename(path)}"
        )


def show_file_status(name, path):

    exists = file_exists(path)

    return {

        "Component": name,

        "Status": (
            "AVAILABLE"
            if exists
            else "NOT FOUND"
        ),

        "File": os.path.basename(path)

    }


# ============================================================
# 6. IDENTIFY DATASET COLUMNS
# ============================================================

stage_col = find_column(
    data,
    [
        "Predicted_Stage",
        "Sleep_Stage",
        "Predicted_Sleep_Stage"
    ]
)

actual_stage_col = find_column(
    data,
    [
        "Actual_Stage",
        "Actual_Sleep_Stage"
    ]
)

stability_col = find_column(
    data,
    [
        "Sleep_Stability_Score",
        "Stability_Score",
        "Adaptive_Stability_Score"
    ]
)

stability_category_col = find_column(
    data,
    [
        "Stability_Category",
        "Sleep_Stability_Category"
    ]
)

transition_probability_col = find_column(
    data,
    [
        "Transition_Probability",
        "Predicted_Transition_Probability",
        "Transition_Risk"
    ]
)

transition_prediction_col = find_column(
    data,
    [
        "Transition_Prediction",
        "Predicted_Transition"
    ]
)

acoustic_decision_col = find_column(
    data,
    [
        "Acoustic_Decision",
        "Decision"
    ]
)

decision_reason_col = find_column(
    data,
    [
        "Decision_Reason",
        "Reason"
    ]
)

epoch_col = find_column(
    data,
    [
        "Epoch_Index",
        "Segment",
        "Epoch"
    ]
)


# ============================================================
# 7. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🌙 SomniLoop AI")

st.sidebar.caption(
    "Adaptive Sleep Stability & Intelligent Acoustic Decision System"
)

st.sidebar.markdown("---")

st.sidebar.subheader("Navigation")

page = st.sidebar.radio(

    "Select Module",

    [

        "Dashboard Overview",

        "Sleep Stage Monitoring",

        "Adaptive Sleep Stability",

        "Transition Risk Prediction",

        "Acoustic Decision Engine",

        "EEG Feature Analysis",

        "Model Performance",

        "Walk-Forward Validation",

        "Integration Status"

    ]

)


st.sidebar.markdown("---")

st.sidebar.success(
    f"Active dataset: {active_step}"
)

st.sidebar.caption(
    "Research prototype | Offline analysis"
)


# ============================================================
# 8. MAIN DATASET VALIDATION
# ============================================================

if data is None:

    st.error(
        "No integrated dataset was found."
    )

    st.write(
        "Run Step 27.4 or Step 25 first."
    )

    st.stop()


if data.empty:

    st.error(
        "The integrated dataset is empty."
    )

    st.stop()


# ============================================================
# 9. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":

    st.title("🌙 SomniLoop AI")

    st.subheader(
        "Integrated Adaptive Sleep Monitoring Dashboard"
    )

    st.markdown("""
    SomniLoop AI is an EEG-based research prototype that combines
    sleep-stage classification, adaptive sleep stability prediction,
    transition risk estimation and an intelligent acoustic cue
    decision engine.
    """)

    st.info(
        f"Currently displaying: {active_dataset_name}"
    )


    total_epochs = len(data)


    average_stability = metric_value(
        data,
        [
            "Sleep_Stability_Score"
        ]
    )


    average_transition = metric_value(
        data,
        [
            "Transition_Probability"
        ]
    )


    evaluated_epochs = 0

    if transition_probability_col:

        evaluated_epochs = int(
            data[transition_probability_col]
            .notna()
            .sum()
        )


    col1, col2, col3, col4 = st.columns(4)


    col1.metric(
        "Total EEG Epochs",
        f"{total_epochs:,}"
    )


    col2.metric(
        "Average Stability",
        f"{average_stability:.2f}"
        if average_stability is not None
        else "N/A"
    )


    col3.metric(
        "Average Transition Risk",
        f"{average_transition:.3f}"
        if average_transition is not None
        else "N/A"
    )


    col4.metric(
        "Transition Predictions",
        f"{evaluated_epochs:,}"
    )


    st.markdown("---")


    st.subheader("SomniLoop AI Processing Pipeline")


    pipeline = [

        "EEG Data Acquisition",

        "EEG Preprocessing",

        "Feature Extraction",

        "Sleep Stage Classification",

        "Adaptive Sleep Stability Prediction",

        "Transition Risk Prediction",

        "Intelligent Acoustic Decision Engine",

        "Offline Simulation",

        "Integrated Dashboard"

    ]


    for index, module in enumerate(
        pipeline,
        start=1
    ):

        st.success(
            f"✓ Module {index}: {module}"
        )


    st.markdown("---")


    # Sleep stage distribution

    st.subheader("Sleep Stage Distribution")


    if stage_col:

        stage_counts = (
            data[stage_col]
            .value_counts()
            .reset_index()
        )

        stage_counts.columns = [
            "Sleep Stage",
            "Epoch Count"
        ]


        fig = px.bar(

            stage_counts,

            x="Sleep Stage",

            y="Epoch Count",

            color="Sleep Stage",

            title="Predicted Sleep Stage Distribution"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


    # Acoustic decision summary

    st.subheader("Acoustic Decision Summary")


    if acoustic_decision_col:

        decision_counts = (
            data[acoustic_decision_col]
            .fillna("UNKNOWN")
            .value_counts()
            .reset_index()
        )

        decision_counts.columns = [
            "Decision",
            "Count"
        ]


        col1, col2 = st.columns(2)


        with col1:

            fig = px.pie(

                decision_counts,

                names="Decision",

                values="Count",

                title="Acoustic Decision Distribution"

            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )


        with col2:

            display_dataframe(
                decision_counts
            )


# ============================================================
# 10. SLEEP STAGE MONITORING
# ============================================================

elif page == "Sleep Stage Monitoring":

    st.title("Sleep Stage Monitoring")

    st.write(
        "Explore the predicted sleep stages across EEG epochs."
    )


    if stage_col is None:

        st.warning(
            "Sleep stage information is unavailable."
        )

    else:

        stage_counts = (
            data[stage_col]
            .value_counts()
            .reset_index()
        )

        stage_counts.columns = [
            "Sleep Stage",
            "Count"
        ]


        st.subheader("Sleep Stage Distribution")


        fig = px.bar(

            stage_counts,

            x="Sleep Stage",

            y="Count",

            color="Sleep Stage"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


        st.subheader("Sleep Stage Timeline")


        plot_data = data.copy()

        plot_data["Epoch_Number"] = np.arange(
            len(plot_data)
        )


        fig = px.scatter(

            plot_data,

            x="Epoch_Number",

            y=stage_col,

            color=stage_col,

            title="Sleep Stage Across EEG Epochs"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


        if actual_stage_col:

            st.subheader(
                "Actual vs Predicted Sleep Stages"
            )


            comparison = data[
                [
                    actual_stage_col,
                    stage_col
                ]
            ].copy()


            comparison.columns = [
                "Actual Stage",
                "Predicted Stage"
            ]


            display_dataframe(
                comparison.head(100)
            )


        else:

            st.info(
                "Actual sleep-stage labels are unavailable."
            )


# ============================================================
# 11. ADAPTIVE SLEEP STABILITY
# ============================================================

elif page == "Adaptive Sleep Stability":

    st.title("Adaptive Sleep Stability")

    st.write("""
    This module analyzes sleep stability using recent sleep-stage
    consistency and EEG feature changes.
    """)


    if stability_col is None:

        st.warning(
            "Sleep stability scores are unavailable."
        )

    else:

        stability = numeric_column(
            data,
            stability_col
        )

        valid = stability.dropna()


        if len(valid) > 0:

            col1, col2, col3 = st.columns(3)


            col1.metric(
                "Average Stability",
                f"{valid.mean():.2f}"
            )


            col2.metric(
                "Maximum Stability",
                f"{valid.max():.2f}"
            )


            col3.metric(
                "Minimum Stability",
                f"{valid.min():.2f}"
            )


            plot_data = data.copy()

            plot_data["Epoch"] = np.arange(
                len(plot_data)
            )

            plot_data["Stability"] = stability


            st.subheader(
                "Adaptive Stability Trend"
            )


            fig = px.line(

                plot_data,

                x="Epoch",

                y="Stability",

                title="Sleep Stability Across Epochs"

            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


            st.subheader(
                "Stability Distribution"
            )


            fig = px.histogram(

                plot_data,

                x="Stability",

                nbins=30

            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


    if stability_category_col:

        st.subheader(
            "Stability Categories"
        )


        category_counts = (
            data[stability_category_col]
            .value_counts()
            .reset_index()
        )


        category_counts.columns = [
            "Category",
            "Count"
        ]


        fig = px.pie(

            category_counts,

            names="Category",

            values="Count",

            title="Sleep Stability Categories"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


        display_dataframe(
            category_counts
        )


# ============================================================
# 12. TRANSITION RISK PREDICTION
# ============================================================

elif page == "Transition Risk Prediction":

    st.title("Transition Risk Prediction")

    st.write("""
    The transition prediction module estimates the probability
    of a change in the predicted sleep stage approximately
    60 seconds ahead.
    """)


    if transition_probability_col:

        probability = numeric_column(
            data,
            transition_probability_col
        )


        valid_probability = probability.dropna()


        col1, col2, col3 = st.columns(3)


        col1.metric(
            "Predicted Epochs",
            len(valid_probability)
        )


        col2.metric(
            "Average Risk",
            f"{valid_probability.mean():.3f}"
            if len(valid_probability) > 0
            else "N/A"
        )


        col3.metric(
            "Maximum Risk",
            f"{valid_probability.max():.3f}"
            if len(valid_probability) > 0
            else "N/A"
        )


        plot_data = data.copy()

        plot_data["Epoch"] = np.arange(
            len(plot_data)
        )

        plot_data["Transition_Risk"] = probability


        st.subheader(
            "Transition Probability Timeline"
        )


        fig = px.line(

            plot_data,

            x="Epoch",

            y="Transition_Risk",

            title="Predicted Transition Risk"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


        st.subheader(
            "Transition Probability Distribution"
        )


        fig = px.histogram(

            plot_data,

            x="Transition_Risk",

            nbins=30

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


    else:

        st.warning(
            "Transition probability is unavailable."
        )


    if transition_prediction_col:

        st.subheader(
            "Transition Prediction Distribution"
        )


        transition_counts = (
            data[transition_prediction_col]
            .value_counts()
            .reset_index()
        )


        transition_counts.columns = [
            "Prediction",
            "Count"
        ]


        fig = px.bar(

            transition_counts,

            x="Prediction",

            y="Count",

            color="Prediction"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


    st.markdown("---")


    st.subheader(
        "Walk-Forward Transition Confusion Matrix"
    )


    if active_step == "Step 27.4":

        show_image(
            STEP27_CONFUSION,
            "Step 27.4 Walk-Forward Confusion Matrix"
        )

    else:

        show_image(
            STEP25_CONFUSION,
            "Step 25 Transition Confusion Matrix"
        )


    st.subheader(
        "Transition Model Metrics"
    )


    if active_step == "Step 27.4":

        display_dataframe(
            step27_metrics
        )

    else:

        display_dataframe(
            step25_metrics
        )


# ============================================================
# 13. ACOUSTIC DECISION ENGINE
# ============================================================

elif page == "Acoustic Decision Engine":

    st.title("Intelligent Acoustic Decision Engine")


    st.write("""
    The decision engine uses predicted sleep stages,
    sleep stability and transition risk to generate
    experimental acoustic cue decisions.
    """)


    if acoustic_decision_col is None:

        st.warning(
            "Acoustic decision information is unavailable."
        )

    else:

        decisions = (
            data[acoustic_decision_col]
            .fillna("UNKNOWN")
            .astype(str)
        )


        decision_counts = (
            decisions
            .value_counts()
            .reset_index()
        )


        decision_counts.columns = [
            "Decision",
            "Count"
        ]


        not_evaluated = int(
            decisions.str.upper()
            .eq("NOT_EVALUATED")
            .sum()
        )


        evaluated = (
            len(data) - not_evaluated
        )


        trigger_count = int(
            decisions.str.upper()
            .eq("TRIGGER")
            .sum()
        )


        col1, col2, col3, col4 = st.columns(4)


        col1.metric(
            "Total Epochs",
            len(data)
        )


        col2.metric(
            "Evaluated",
            evaluated
        )


        col3.metric(
            "TRIGGER",
            trigger_count
        )


        col4.metric(
            "NOT EVALUATED",
            not_evaluated
        )


        st.subheader(
            "Acoustic Decision Distribution"
        )


        fig = px.pie(

            decision_counts,

            names="Decision",

            values="Count",

            title="Acoustic Decision Distribution"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


        display_dataframe(
            decision_counts
        )


        if stage_col:

            st.subheader(
                "Stage-wise Acoustic Decisions"
            )


            stage_decisions = pd.crosstab(

                data[stage_col],

                decisions

            )


            st.dataframe(
                stage_decisions,
                use_container_width=True
            )


        if decision_reason_col:

            st.subheader(
                "Decision Reasons"
            )


            reasons = (
                data[decision_reason_col]
                .fillna("Not specified")
                .value_counts()
                .reset_index()
            )


            reasons.columns = [
                "Reason",
                "Count"
            ]


            display_dataframe(
                reasons
            )


        if stability_col and transition_probability_col:

            st.subheader(
                "Stability vs Transition Risk"
            )


            scatter_data = data.copy()


            scatter_data["Stability"] = numeric_column(
                data,
                stability_col
            )


            scatter_data["Transition_Risk"] = numeric_column(
                data,
                transition_probability_col
            )


            scatter_data["Decision"] = decisions


            fig = px.scatter(

                scatter_data,

                x="Stability",

                y="Transition_Risk",

                color="Decision",

                hover_data=(
                    [stage_col]
                    if stage_col
                    else None
                )

            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


        if active_step == "Step 27.4":

            st.subheader(
                "Step 27.4 Acoustic Summary"
            )

            display_dataframe(
                step27_acoustic
            )

        else:

            st.subheader(
                "Step 25 Acoustic Summary"
            )

            display_dataframe(
                step25_acoustic
            )


        st.info("""
        The acoustic decision engine produces software decisions only.
        It does not play sounds or deliver phase-locked acoustic
        stimulation.
        """)


# ============================================================
# 14. EEG FEATURE ANALYSIS
# ============================================================

elif page == "EEG Feature Analysis":

    st.title("EEG Feature Analysis")

    st.write(
        "Explore EEG features extracted from the Sleep-EDF recording."
    )


    excluded_columns = [

        stage_col,

        actual_stage_col,

        stability_category_col,

        acoustic_decision_col,

        decision_reason_col

    ]


    numeric_features = []


    for column in data.columns:

        if column in excluded_columns:

            continue


        converted = pd.to_numeric(
            data[column],
            errors="coerce"
        )


        if converted.notna().sum() > 0:

            numeric_features.append(
                column
            )


    if numeric_features:

        selected_feature = st.selectbox(

            "Select EEG Feature",

            numeric_features

        )


        values = numeric_column(
            data,
            selected_feature
        )


        valid = values.dropna()


        col1, col2, col3 = st.columns(3)


        col1.metric(
            "Mean",
            f"{valid.mean():.4f}"
            if len(valid) else "N/A"
        )


        col2.metric(
            "Maximum",
            f"{valid.max():.4f}"
            if len(valid) else "N/A"
        )


        col3.metric(
            "Minimum",
            f"{valid.min():.4f}"
            if len(valid) else "N/A"
        )


        plot_data = pd.DataFrame({

            "Epoch": np.arange(len(data)),

            "Feature": values

        })


        st.subheader(
            f"{selected_feature} Timeline"
        )


        fig = px.line(

            plot_data,

            x="Epoch",

            y="Feature"

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


        st.subheader(
            "Feature Distribution"
        )


        fig = px.histogram(

            plot_data,

            x="Feature",

            nbins=40

        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )


    else:

        st.info(
            "No numeric EEG features were found."
        )


# ============================================================
# 15. MODEL PERFORMANCE
# ============================================================

elif page == "Model Performance":

    st.title("Model Performance")


    st.write("""
    Compare sleep-stage classification performance and
    transition prediction performance.
    """)


    st.subheader(
        "Sleep Stage Classification Models"
    )


    if step24_comparison is not None:

        display_dataframe(
            step24_comparison
        )


        numeric_columns = (
            step24_comparison
            .select_dtypes(include=np.number)
            .columns.tolist()
        )


        model_name_col = find_column(

            step24_comparison,

            [
                "Model",
                "Model_Name",
                "Model Type",
                "Model_Type"
            ]

        )


        if numeric_columns and model_name_col:

            selected_metric = st.selectbox(

                "Select classification metric",

                numeric_columns

            )


            fig = px.bar(

                step24_comparison,

                x=model_name_col,

                y=selected_metric,

                color=model_name_col,

                title=f"Classification Comparison: {selected_metric}"

            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )


    else:

        st.info(
            "Step 24 classification comparison file not found."
        )


    st.markdown("---")


    st.subheader(
        "Transition Model Comparison"
    )


    if step275_comparison is not None:

        display_dataframe(
            step275_comparison
        )


        numeric_columns = [

            column

            for column in [
                "Accuracy",
                "Precision",
                "Recall",
                "F1_Score"
            ]

            if column in step275_comparison.columns

        ]


        if numeric_columns:

            selected_metric = st.selectbox(

                "Select transition metric",

                numeric_columns,

                key="transition_metric"

            )


            name_col = find_column(

                step275_comparison,

                ["Step", "Model"]

            )


            if name_col:

                fig = px.bar(

                    step275_comparison,

                    x=name_col,

                    y=selected_metric,

                    color=name_col,

                    title=f"Transition Model: {selected_metric}"

                )


                st.plotly_chart(
                    fig,
                    use_container_width=True
                )


    else:

        st.info(
            "Step 27.5 comparison file not found."
        )


    st.markdown("---")


    st.subheader(
        "Transition Confusion Matrix"
    )


    show_image(
        STEP27_CONFUSION,
        "Step 27.4 Walk-Forward Confusion Matrix"
    )


# ============================================================
# 16. WALK-FORWARD VALIDATION
# ============================================================

elif page == "Walk-Forward Validation":

    st.title(
        "Walk-Forward Validation"
    )


    st.write("""
    This module presents the expanding-window transition
    prediction experiment introduced in Step 27.4.
    """)


    if step27_data is None:

        st.warning(
            "Step 27.4 walk-forward dataset was not found."
        )

    else:

        total = len(step27_data)


        probability_col = find_column(

            step27_data,

            ["Transition_Probability"]

        )


        actual_transition_col = find_column(

            step27_data,

            ["Actual_Transition"]

        )


        if probability_col:

            prediction_count = int(

                step27_data[
                    probability_col
                ].notna().sum()

            )

        else:

            prediction_count = 0


        if actual_transition_col and probability_col:

            evaluated_count = int(

                (

                    step27_data[
                        actual_transition_col
                    ].notna()

                    &

                    step27_data[
                        probability_col
                    ].notna()

                ).sum()

            )

        else:

            evaluated_count = 0


        unevaluated_count = (
            total - evaluated_count
        )


        coverage = (
            evaluated_count / total * 100
            if total > 0
            else 0
        )


        col1, col2, col3, col4 = st.columns(4)


        col1.metric(
            "Total Epochs",
            f"{total:,}"
        )


        col2.metric(
            "Predictions Generated",
            f"{prediction_count:,}"
        )


        col3.metric(
            "Evaluated Epochs",
            f"{evaluated_count:,}"
        )


        col4.metric(
            "Evaluation Coverage",
            f"{coverage:.2f}%"
        )


        st.markdown("---")


        st.subheader(
            "Walk-Forward Transition Metrics"
        )


        display_dataframe(
            step27_metrics
        )


        st.subheader(
            "Step 25 vs Step 27.4 Comparison"
        )


        display_dataframe(
            step275_comparison
        )


        st.subheader(
            "Model Comparison Chart"
        )


        show_image(
            STEP275_CHART,
            "Step 25 and Step 27.4 comparison"
        )


        st.subheader(
            "Walk-Forward Training History"
        )


        display_dataframe(
            step27_history
        )


        st.subheader(
            "Transition Confusion Matrix"
        )


        show_image(
            STEP27_CONFUSION,
            "Walk-Forward Transition Confusion Matrix"
        )


        st.subheader(
            "Acoustic Decision Analysis"
        )


        show_image(
            STEP275_ACOUSTIC_CHART,
            "Step 27.4 Acoustic Decision Distribution"
        )


        st.subheader(
            "Stage-wise Decision Analysis"
        )


        display_dataframe(
            step275_stage_analysis
        )


        st.info("""
        The initial training window is not counted as an
        out-of-sample evaluation period. The final two epochs
        have no available future transition labels.

        Transition targets are based on changes in predicted
        sleep stages, not independently verified physiological
        transitions.
        """)


# ============================================================
# 17. INTEGRATION STATUS
# ============================================================

elif page == "Integration Status":

    st.title(
        "Integrated Pipeline Status"
    )


    st.write("""
    Check the availability of the generated SomniLoop AI
    datasets, models, reports and validation results.
    """)


    required_files = {

        "Step 25 Integrated Dataset": STEP25_DATA,

        "Step 25 Transition Metrics": STEP25_METRICS,

        "Step 25 Acoustic Summary": STEP25_ACOUSTIC,

        "Step 27.4 Walk-Forward Dataset": STEP27_DATA,

        "Step 27.4 Transition Metrics": STEP27_METRICS,

        "Step 27.4 Acoustic Summary": STEP27_ACOUSTIC,

        "Step 27.4 Transition Model": os.path.join(
            BASE_DIR,
            "models",
            "somniloop_step27_4_transition_model.pkl"
        ),

        "Step 27.4 Training History": STEP27_HISTORY,

        "Step 27.5 Validation Report": STEP275_REPORT,

        "Step 27.5 Validation Checks": STEP275_CHECKS,

        "Step 24 Model Comparison": STEP24_COMPARISON

    }


    status_rows = [

        show_file_status(name, path)

        for name, path in required_files.items()

    ]


    status_df = pd.DataFrame(
        status_rows
    )


    display_dataframe(
        status_df
    )


    available_count = int(

        (
            status_df["Status"] == "AVAILABLE"
        ).sum()

    )


    total_files = len(status_df)


    col1, col2 = st.columns(2)


    col1.metric(
        "Available Files",
        available_count
    )


    col2.metric(
        "Total Required Files",
        total_files
    )


    st.markdown("---")


    st.subheader(
        "Step 27.5 Validation Checks"
    )


    if step275_checks is not None:

        display_dataframe(
            step275_checks
        )


        if "Status" in step275_checks.columns:

            passed = int(

                (
                    step275_checks["Status"] == "PASS"
                ).sum()

            )

            failed = int(

                (
                    step275_checks["Status"] == "FAIL"
                ).sum()

            )


            col1, col2 = st.columns(2)


            col1.metric(
                "Passed Checks",
                passed
            )


            col2.metric(
                "Failed Checks",
                failed
            )


    st.markdown("---")


    st.subheader(
        "Dataset Information"
    )


    st.write(
        f"Active dataset: {active_dataset_name}"
    )


    st.write(
        f"Total rows: {len(data):,}"
    )


    st.write(
        f"Total columns: {len(data.columns)}"
    )


    with st.expander(
        "View dataset columns"
    ):

        st.write(
            list(data.columns)
        )


    with st.expander(
        "Preview integrated dataset"
    ):

        display_dataframe(
            data.head(100)
        )


    st.markdown("---")


    st.subheader(
        "Step 27.4 Integration Report"
    )


    report = load_text(
        STEP27_REPORT
    )


    if report:

        st.text(report)

    else:

        st.info(
            "Step 27.4 report is unavailable."
        )


    st.subheader(
        "Step 27.5 Validation Report"
    )


    validation_report = load_text(
        STEP275_REPORT
    )


    if validation_report:

        st.text(
            validation_report
        )

    else:

        st.info(
            "Step 27.5 report is unavailable."
        )


# ============================================================
# 18. FOOTER
# ============================================================

st.markdown("---")


st.caption(
    "🌙 SomniLoop AI | Adaptive Sleep Stability "
    "& Intelligent Acoustic Decision Engine"
)


st.caption(
    "Educational research prototype | Offline EEG analysis"
)


st.caption(
    "Not clinically validated. No live EEG monitoring "
    "or actual acoustic stimulation is performed."
)