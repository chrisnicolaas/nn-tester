import sys
import json
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import os
import time
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

def log_debug(msg):
    print(msg, flush=True)

def report_progress(epoch, total, loss):
    print(f"PROGRESS:{{\"epoch\": {epoch}, \"total\": {total}, \"loss\": {loss}}}", flush=True)

def run_training(data_json, config):
    try:
        log_debug("[Step 1/5] Keras CNN_BILSTM_ATTN Specialist handshaking started...")
        df = pd.DataFrame(data_json).replace(-999.0, np.nan).ffill().fillna(0)
        targets = [t for t in ['WS50M', 'WD50M', 'ALLSKY_SFC_SW_DWN'] if t in df.columns and t in config.get('targets', [config.get('target', 'ALLSKY_SFC_SW_DWN')])] 
        inputs = [i for i in config.get('inputs', []) if i in df.columns and i not in targets] 
        cols_to_use = inputs + targets
        df = df[cols_to_use]
        
        window_size = 24
        scaler = MinMaxScaler()
        scaled_data = scaler.fit_transform(df)
        
        X, y = [], []
        for i in range(len(scaled_data) - window_size):
            X.append(scaled_data[i : i + window_size])
            y.append(scaled_data[i + window_size, -len(targets):])
        X, y = np.array(X), np.array(y)
        
        split_idx = int(len(X) * 0.8)
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        log_debug("[Step 2/5] Designing Keras CNN_BILSTM_ATTN Topology...")
        log_debug("> Trace: Building CNN_BILSTM_ATTN with window_size " + str(window_size))
        
        model = models.Sequential([
            layers.Conv1D(filters=64, kernel_size=3, activation="relu", input_shape=(window_size, X.shape[2])),
            layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
            layers.Attention(),
            layers.Flatten(),
            layers.Dense(len(targets))
        ]) # Attention layer usage simplified
        
        log_debug("[Step 3/5] Compiling Keras CNN_BILSTM_ATTN Architecture...")
        model.compile(optimizer='adam', loss='mse')
        
        epochs = config.get('epochs', 10)
        progress_callback = callbacks.LambdaCallback(
            on_epoch_end=lambda epoch, logs: report_progress(epoch + 1, epochs, logs['loss'])
        )
        
        log_debug("[Step 4/5] Executing Neural Gradient Descent...")
        model.fit(X_train, y_train, epochs=epochs, batch_size=64, verbose=0, callbacks=[progress_callback])
        
        log_debug("[Step 5/5] Synthesizing 1-Year Forecast...")
        y_pred_scaled = model.predict(X_test, verbose=0)
        
        dummy_pred = np.zeros((len(y_pred_scaled), len(cols_to_use)))
        dummy_pred[:, -len(targets):] = y_pred_scaled.reshape(-1, len(targets))
        y_pred = np.maximum(scaler.inverse_transform(dummy_pred)[:, -len(targets):], 0)
        
        dummy_test = np.zeros((len(y_test), len(cols_to_use)))
        dummy_test[:, -len(targets):] = y_test.reshape(-1, len(targets))
        y_true = scaler.inverse_transform(dummy_test)[:, -len(targets):]
        
        plot_path = os.path.join(os.path.dirname(__file__), '..', 'data', f"scatter_keras_cnn_{int(time.time())}.png")
        if not os.path.exists(os.path.dirname(plot_path)):
            os.makedirs(os.path.dirname(plot_path))
        plt.figure(figsize=(8, 6))
        plt.style.use('dark_background')
        plt.scatter(y_true[:, 0], y_pred[:, 0], alpha=0.4, color='#ffcc00', s=10)
        plt.savefig(plot_path)
        plt.close()

        results = {
            "framework": "KERAS",
            "architecture": "CNN",
            "forecast_values": {},
            "actual_values": {},
            "r2_per_target": {},
            "rmse_per_target": {},
            "mae_per_target": {},
            "mape_per_target": {},
            "scatter_plot": os.path.abspath(plot_path),
            "residuals": (y_true[:, 0] - y_pred[:, 0]).tolist()[-500:]
        }

        for i, target_name in enumerate(targets):
            y_t = y_true[:, i]
            y_p = y_pred[:, i]
            results["forecast_values"][target_name] = y_p.tolist()
            results["actual_values"][target_name] = y_t.tolist()
            results["r2_per_target"][target_name] = round(r2_score(y_t, y_p), 4)
            results["rmse_per_target"][target_name] = round(np.sqrt(mean_squared_error(y_t, y_p)), 4)
            results["mae_per_target"][target_name] = round(mean_absolute_error(y_t, y_p), 4)
            if target_name == 'ALLSKY_SFC_SW_DWN':
                mask = y_t > 0
                results["mape_per_target"][target_name] = round(mean_absolute_percentage_error(y_t[mask], y_p[mask]) * 100, 2) if np.any(mask) else 0.0
            else:
                results["mape_per_target"][target_name] = round(mean_absolute_percentage_error(y_t, y_p) * 100, 2)

        results["r2"] = np.mean(list(results["r2_per_target"].values()))
        results["rmse"] = np.mean(list(results["rmse_per_target"].values()))
        results["mae"] = np.mean(list(results["mae_per_target"].values()))
        results["mape"] = np.mean(list(results["mape_per_target"].values()))

        return results
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r') as f:
            task = json.load(f)
        print(json.dumps(run_training(task.get('data'), task.get('config'))))
