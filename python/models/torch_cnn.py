import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import os
import time
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

def log_debug(msg):
    print(msg, flush=True)

def report_progress(epoch, total, loss):
    print(f"PROGRESS:{{\"epoch\": {epoch}, \"total\": {total}, \"loss\": {loss}}}", flush=True)

class CNNModel(nn.Module):
    def __init__(self, input_dim, window_size, output_dim):
        super(CNNModel, self).__init__()
        self.trace = ["nn.Conv1d(input_dim, 64, kernel_size=3)", "nn.MaxPool1d(2)", "nn.Linear"]
        self.conv = nn.Conv1d(input_dim, 64, kernel_size=3)
        self.pool = nn.MaxPool1d(2)
        # Calculate flattened size
        conv_out_size = window_size - (3 - 1) # No padding
        pool_out_size = conv_out_size // 2
        self.fc1 = nn.Linear(64 * pool_out_size, 50)
        self.fc2 = nn.Linear(50, output_dim)
    def forward(self, x):
        x = x.transpose(1, 2)
        x = torch.relu(self.conv(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

def run_training(data_json, config):
    try:
        log_debug("[Step 1/5] Torch CNN Specialist handshaking started...")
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
        
        X_train_t = torch.FloatTensor(X_train)
        y_train_t = torch.FloatTensor(y_train).view(-1, len(targets))
        X_test_t = torch.FloatTensor(X_test)
        
        log_debug("[Step 2/5] Designing Torch CNN Topology...")
        model = CNNModel(input_dim=len(cols_to_use), window_size=window_size, output_dim=len(targets))
        for t in model.trace:
            log_debug("> Trace: " + t)

        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        
        epochs = config.get('epochs', 10)
        batch_size = 64
        
        log_debug("[Step 3/5] Initializing Neural Weights...")
        log_debug("[Step 4/5] Executing Neural Gradient Descent...")
        for epoch in range(1, epochs + 1):
            model.train()
            epoch_loss = 0
            permutation = torch.randperm(X_train_t.size(0))
            for i in range(0, X_train_t.size(0), batch_size):
                indices = permutation[i:i+batch_size]
                batch_x, batch_y = X_train_t[indices], y_train_t[indices]
                optimizer.zero_grad()
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            report_progress(epoch, epochs, epoch_loss / max(1, (X_train_t.size(0) // batch_size)))
            
        log_debug("[Step 5/5] Synthesizing 1-Year Forecast...")
        model.eval()
        with torch.no_grad():
            y_pred_scaled = model(X_test_t).numpy()
        
        dummy_pred = np.zeros((len(y_pred_scaled), len(cols_to_use)))
        dummy_pred[:, -len(targets):] = y_pred_scaled.reshape(-1, len(targets))
        y_pred = np.maximum(scaler.inverse_transform(dummy_pred)[:, -len(targets):], 0)
        
        dummy_test = np.zeros((len(y_test), len(cols_to_use)))
        dummy_test[:, -len(targets):] = y_test.reshape(-1, len(targets))
        y_true = scaler.inverse_transform(dummy_test)[:, -len(targets):]
        
        plot_path = os.path.join(os.path.dirname(__file__), '..', 'data', f"scatter_pytorch_cnn_{int(time.time())}.png")
        if not os.path.exists(os.path.dirname(plot_path)):
            os.makedirs(os.path.dirname(plot_path))
        plt.figure(figsize=(8, 6))
        plt.style.use('dark_background')
        plt.scatter(y_true[:, 0], y_pred[:, 0], alpha=0.4, color='#ffcc00', s=10)
        plt.savefig(plot_path)
        plt.close()

        results = {
            "framework": "PYTORCH",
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
        import traceback
        log_debug(f"[CRITICAL] Model failure: {str(e)}")
        log_debug(traceback.format_exc())
        return {"error": str(e)}

if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], 'r') as f:
            task = json.load(f)
        print(json.dumps(run_training(task.get('data'), task.get('config'))))
