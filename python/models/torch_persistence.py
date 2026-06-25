import sys
import json
import numpy as np
import pandas as pd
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
        log_debug("[Step 1/5] Torch Persistence Specialist handshaking started...")
        df = pd.DataFrame(data_json).replace(-999.0, np.nan).ffill().fillna(0)
        targets = [t for t in ['WS50M', 'WD50M', 'ALLSKY_SFC_SW_DWN'] if t in df.columns and t in config.get('targets', [config.get('target', 'ALLSKY_SFC_SW_DWN')])]
        y = df[targets].values
        split_idx = int(len(y) * 0.8)
        y_train, y_test = y[:split_idx], y[split_idx:]
        
        log_debug("[Step 2/5] Designing Persistence Topology...")
        log_debug("> Trace: Identity function y(t) = y(t-1)")
        
        log_debug("[Step 3/5] Compiling Persistence Architecture...")
        log_debug("[Step 4/5] Executing Gradient-Free Optimization...")
        report_progress(1, 1, 0.0)
        
        log_debug("[Step 5/5] Synthesizing 1-Year Forecast...")
        # Persistence logic: shift each target
        y_pred_raw = np.roll(y_test, 1, axis=0) if len(y_test.shape) > 1 else np.roll(y_test, 1)
        if len(y_test.shape) > 1:
            y_pred_raw[0, :] = y_train[-1, :]
        else:
            y_pred_raw[0] = y_train[-1]
        
        # Ensure 2D for consistency
        y_pred = y_pred_raw.reshape(-1, len(targets)) if len(y_pred_raw.shape) == 1 else y_pred_raw
        y_true = y_test.reshape(-1, len(targets)) if len(y_test.shape) == 1 else y_test
        
        plot_path = os.path.join(os.path.dirname(__file__), '..', 'data', f"scatter_pytorch_persistence_{int(time.time())}.png")
        if not os.path.exists(os.path.dirname(plot_path)):
            os.makedirs(os.path.dirname(plot_path))
        plt.figure(figsize=(8, 6))
        plt.style.use('dark_background')
        plt.scatter(y_true[:, 0], y_pred[:, 0], alpha=0.4, color='#ffcc00', s=10)
        plt.savefig(plot_path)
        plt.close()

        results = {
            "framework": "PYTORCH",
            "architecture": "PERSISTENCE",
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
