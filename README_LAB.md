# 🧠 NN-Tester Mk. VII: Intelligence Lab
### High-Performance Neural Solar & Wind Forecasting Environment

The **NN-Tester Mk. VII** is a professional research platform designed to benchmark neural network architectures against real-world climatology. It provides a seamless bridge between a reactive **SvelteKit** frontend and a high-performance **Python ML** backend (PyTorch/TensorFlow).

---

## 🚀 The Multi-Stage Workflow

The application guides you through a strict **4-Stage Convergence Pipeline**:

1.  **STAGE 1: WORLD ENGINE (Map Selection)**  
    Select global coordinates via the integrated **MapLibre GL** world map. Target coordinates are "Locked" with a lab-synced pulsing marker.
    
2.  **STAGE 2: INTELLIGENCE UPLINK (Data Fetching)**  
    The system downlinks 5 years of hourly data directly from the **NASA POWER API**. Data is verified, cleaned (Purge Protocol), and cached locally.

3.  **STAGE 3: NEURAL CONVERGENCE (Training)**  
    Select your architecture and framework (Torch/Keras). The app provides real-time training telemetry via a **Circular Epoch Ring** and live **Loss Metrics**.

4.  **STAGE 4: SYNTHESIS (Diagnostics)**  
    View a comprehensive **1-Year Forecast**, analyze model calibration on the **Scatterplot Matrix**, and verify performance against a **Persistence Baseline**.

---

## 🧪 Dual-Lab Environments

The UI reactively shifts its identity and logic based on your research focus:

*   ☀️ **SOLAR LAB (Neon Yellow):** Benchmarking **GHI** (Global Horizontal Irradiance). Features daylight-aware MAPE calculation to ignore nighttime zero-value noise.
*   💨 **WIND LAB (Electric Blue):** Benchmarking **Wind Speed (50m)**. Utilizes full 24-hour cycle evaluation for robust atmospheric analysis.

---

## 🏗️ The Intelligence Suite (30+ Architectures)

Models are tiered by complexity to support hierarchical benchmarking:

*   **TIER 1 (Baseline):** Persistence (Naive) and MLP (Dense/Linear) models.
*   **TIER 2 (Temporal):** LSTM, GRU, Bidirectional LSTM, Simple CNN, and GCN.
*   **TIER 3 (Hybrids):** SOTA models including **CNN-LSTM**, **Temporal ConvNets (TCN)**, **Informer (Transformers)**, and **ClimODE (Neural ODEs)**.

---

## 🛠️ Diagnostics & Integrity

*   **Black Box Diagnostic:** A real-time log stream showing orchestrator handshake, model topology traces, and pipeline status.
*   **Target-Aware MAPE:** Automatically switches calculation logic based on the target variable (Solar vs. Wind).
*   **Persistence Baseline R²:** Every model run is automatically compared against a "Naive Persistence" guess to verify actual model intelligence.
*   **Residual Pulse Chart:** A visual heartbeat of model error delta (Actual - Predicted).

---

## 📦 Technical Architecture
*   **Frontend:** SvelteKit (UI/UX)
*   **Desktop:** Electron (IPC/Secure Protocol)
*   **Engine:** Python 3.10 Sidecar
*   **Libraries:** PyTorch, TensorFlow/Keras, Scikit-Learn, Seaborn, MapLibre GL.

---
**Author:** SIDS-Apex  
**Environment:** MK. VII Intelligence Lab
