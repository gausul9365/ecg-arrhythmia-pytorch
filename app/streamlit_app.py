# python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload


from pathlib import Path

import numpy as np
import requests
import streamlit as st
import matplotlib.pyplot as plt

from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize


# CONFIGURATION

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TEST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "test.npz"

API_URL = "http://127.0.0.1:8000/predict"

CLASS_NAMES = {
    0: "N",
    1: "S",
    2: "V",
    3: "F",
    4: "Q",
}

CLASS_DESCRIPTIONS = {
    "N": "Normal",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
    "Q": "Unknown / Unclassifiable",
}


# PAGE CONFIGURATION

st.set_page_config(
    page_title="ECG Arrhythmia Classifier",
    page_icon="❤️",
    layout="wide",
)

st.title("❤️ ECG Arrhythmia Classifier")

st.caption(
    "Patient-aware ECG classification using ResNet1D, "
    "Temperature Scaling and 1D Grad-CAM."
)

st.divider()


# LOAD PREPROCESSED DS2 DATA

@st.cache_data
def load_test_data():
    if not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DATA_PATH}"
        )

    with np.load(TEST_DATA_PATH) as data:
        X = data["X"]
        y = data["y"]

    return X, y


# INPUT SELECTION

st.subheader("1. Select ECG Input")

input_mode = st.radio(
    "Choose input source",
    ["Preloaded DS2 sample", "Upload ECG"],
    horizontal=True,
)

signal = None
true_label = None

if input_mode == "Preloaded DS2 sample":

    try:
        X_test, y_test = load_test_data()

        available_classes = [
            class_id
            for class_id in [0, 1, 2, 3]
            if np.any(y_test == class_id)
        ]

        selected_class = st.selectbox(
            "Select heartbeat class",
            available_classes,
            format_func=lambda x: (
                f"{CLASS_NAMES[x]} - "
                f"{CLASS_DESCRIPTIONS[CLASS_NAMES[x]]}"
            ),
        )

        matching_indices = np.where(
            y_test == selected_class
        )[0]

        selected_indices = matching_indices[:20]

        selected_index = st.selectbox(
            "Select heartbeat sample",
            selected_indices.tolist(),
            format_func=lambda x: f"DS2 heartbeat #{x}",
        )

        signal = X_test[selected_index].astype(np.float32)
        true_label = CLASS_NAMES[selected_class]

        st.info(
            f"Selected DS2 sample. Ground-truth class: {true_label}"
        )

    except Exception as error:
        st.error(f"Could not load DS2 samples: {error}")


else:

    uploaded_file = st.file_uploader(
        "Upload a 360-sample ECG signal",
        type=["npy", "csv"],
    )

    if uploaded_file is not None:

        try:
            if uploaded_file.name.lower().endswith(".npy"):
                signal = np.load(
                    uploaded_file,
                    allow_pickle=False,
                )

            else:
                signal = np.genfromtxt(
                    uploaded_file,
                    delimiter=",",
                    dtype=np.float32,
                )

            signal = np.asarray(signal).squeeze()

            if signal.ndim != 1:
                st.error(
                    "Please upload a single-channel 1D ECG signal."
                )
                signal = None

            elif len(signal) != 360:
                st.error(
                    f"Expected exactly 360 samples, "
                    f"but received {len(signal)}."
                )
                signal = None

            elif not np.isfinite(signal).all():
                st.error("The uploaded signal contains invalid values.")
                signal = None

            else:
                signal = signal.astype(np.float32)
                st.success("ECG signal uploaded successfully.")

        except Exception as error:
            st.error(f"Unable to read uploaded file: {error}")
            signal = None


# ECG PREVIEW

if signal is not None:

    st.subheader("2. ECG Signal Preview")

    fig, ax = plt.subplots(figsize=(12, 3))

    ax.plot(
        np.arange(len(signal)),
        signal,
        linewidth=1.2,
    )

    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Amplitude")
    ax.set_title("Input ECG Waveform")
    ax.grid(alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)


# PREDICTION

if signal is not None:

    st.divider()
    st.subheader("3. Arrhythmia Prediction")

    if st.button(
        "Analyze ECG",
        type="primary",
        use_container_width=True,
    ):

        try:
            response = requests.post(
                API_URL,
                json={
                    "signal": signal.tolist()
                },
                timeout=30,
            )

            response.raise_for_status()

            result = response.json()

            predicted_class = result["predicted_class"]
            probabilities = result["calibrated_probabilities"]
            gradcam = np.asarray(result["gradcam"])

            if gradcam.shape != (360,):
                raise ValueError("Invalid Grad-CAM shape.")

            if np.any(gradcam < 0) or np.any(gradcam > 1):
                raise ValueError("Grad-CAM values must be between 0 and 1.")

            probability_values = np.array(
                list(probabilities.values()),
                dtype=np.float64,
            )

            if not np.isfinite(probability_values).all():
                raise ValueError("Invalid probability values.")

            if not np.isclose(probability_values.sum(), 1.0, atol=1e-5):
                raise ValueError("Class probabilities do not sum to 1.")
            
            if len(gradcam) != 360:
                raise ValueError(
                    "Invalid Grad-CAM output length."
                )

            if not np.isfinite(gradcam).all():
                raise ValueError(
                    "Grad-CAM contains invalid values."
                )

            st.session_state["prediction_result"] = result
            st.session_state["prediction_signal"] = signal.copy()
            st.session_state["true_label"] = true_label

        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot connect to FastAPI. "
                "Make sure the backend is running."
            )

        except requests.exceptions.RequestException as error:
            st.error(f"API request failed: {error}")

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# DISPLAY PREDICTION RESULT

if "prediction_result" in st.session_state:

    result = st.session_state["prediction_result"]
    display_signal = st.session_state["prediction_signal"]

    predicted_class = result["predicted_class"]
    probabilities = result["calibrated_probabilities"]
    gradcam = np.asarray(result["gradcam"])

    st.divider()
    st.subheader("4. Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Arrhythmia",
            predicted_class,
        )

        st.caption(
            CLASS_DESCRIPTIONS[predicted_class]
        )

    with col2:
        st.metric(
            "Inference Latency",
            f"{result['inference_time_ms']:.3f} ms",
        )

    previous_true_label = st.session_state.get("true_label")

    if previous_true_label is not None:

        if predicted_class == previous_true_label:
            st.success(
                f"Prediction matches ground truth: {previous_true_label}"
            )
        else:
            st.warning(
                f"Ground truth: {previous_true_label} | "
                f"Prediction: {predicted_class}"
            )

    # GRAD-CAM WAVEFORM OVERLAY

    st.subheader("5. ECG Waveform + Grad-CAM")

    fig, ax = plt.subplots(figsize=(14, 4))

    x = np.arange(len(display_signal))

    points = np.array([x, display_signal]).T.reshape(-1, 1, 2)

    segments = np.concatenate(
        [points[:-1], points[1:]],
        axis=1,
    )

    segment_importance = (
        gradcam[:-1] + gradcam[1:]
    ) / 2

    line_collection = LineCollection(
        segments,
        cmap="turbo",
        norm=Normalize(vmin=0, vmax=1),
    )

    line_collection.set_array(segment_importance)
    line_collection.set_linewidth(2)

    ax.add_collection(line_collection)

    ax.set_xlim(0, len(display_signal) - 1)

    signal_min = float(np.min(display_signal))
    signal_max = float(np.max(display_signal))
    margin = max((signal_max - signal_min) * 0.1, 0.1)

    ax.set_ylim(signal_min - margin, signal_max + margin)

    ax.set_xlabel("Sample Index")
    ax.set_ylabel("Normalized ECG Amplitude")
    ax.set_title("ECG with Grad-CAM Importance Overlay")
    ax.grid(alpha=0.25)

    colorbar = fig.colorbar(
        line_collection,
        ax=ax,
    )

    colorbar.set_label("Grad-CAM Importance")

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        "Warmer colors indicate regions receiving higher Grad-CAM importance."
    )

    # CALIBRATED PROBABILITIES

    st.subheader("6. Calibrated Class Probabilities")

    class_order = ["N", "S", "V", "F", "Q"]

    probability_values = [
        probabilities[class_name]
        for class_name in class_order
    ]

    fig, ax = plt.subplots(figsize=(10, 4))

    bars = ax.bar(
        class_order,
        probability_values,
    )

    ax.set_xlabel("AAMI Class")
    ax.set_ylabel("Probability")
    ax.set_title("Temperature-Scaled Class Probabilities")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(bars, probability_values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    st.pyplot(fig)
    plt.close(fig)

    st.caption(
        f"Probability sum: {sum(probability_values):.6f}"
    )

    st.divider()

    st.caption(
        "Research demonstration only. This classifier is not "
        "a certified medical diagnostic system."
    )
