import torch
import torch.nn as nn

class PyTorchLayerReference(nn.Module):
    def __init__(self):
        super(PyTorchLayerReference, self).__init__()
        
        # --- 1. CORE / DENSE LAYERS ---
        # input_features=5, output_features=10
        self.dense = nn.Linear(in_features=5, out_features=10)
        self.dropout = nn.Dropout(p=0.5)
        
        # --- 2. CONVOLUTIONAL LAYERS (For Time-Series / 1D Data) ---
        # useful for extracting temporal features from sequences like weather data
        # in_channels=1 (e.g. 1 variable like Solar GHI), out_channels=16 (filters), kernel_size=3
        self.conv1d = nn.Conv1d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        
        # For Spatial/Image Data (if visualizing weather maps)
        self.conv2d = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)

        # --- 3. POOLING LAYERS ---
        # Reduces dimensionality
        self.maxpool1d = nn.MaxPool1d(kernel_size=2)
        self.avgpool1d = nn.AvgPool1d(kernel_size=2)

        # --- 4. RECURRENT LAYERS (For Sequence Prediction) ---
        # input_size=16 (features from Conv1D), hidden_size=32 (memory state cells)
        self.lstm = nn.LSTM(input_size=16, hidden_size=32, num_layers=2, batch_first=True)
        self.gru = nn.GRU(input_size=16, hidden_size=32, num_layers=1, batch_first=True)
        self.rnn = nn.RNN(input_size=16, hidden_size=32, num_layers=1, batch_first=True)

        # --- 5. NORMALIZATION LAYERS ---
        # Stabilizes training variables
        self.batch_norm1d = nn.BatchNorm1d(num_features=16) 

        # --- 6. ACTIVATION FUNCTIONS ---
        self.relu = nn.ReLU()
        self.leaky_relu = nn.LeakyReLU()
        self.tanh = nn.Tanh()

    def forward(self, x):
        # A simple pass demonstrating extraction -> sequence modeling -> dense output
        """
        Example input x shape for time-series: 
        (batch_size, channels, sequence_length) -> e.g. (32, 1, 24 hours)
        """
        # 1. Convolutional extraction
        x = self.conv1d(x)          # -> (32, 16, 24)
        x = self.batch_norm1d(x)    # Normalize channels
        x = self.relu(x)
        x = self.maxpool1d(x)       # -> (32, 16, 12)
        
        # 2. Prepare for LSTM (LSTM expects (batch, seq, features) if batch_first=True)
        # We must swap dimensions from (batch, channels, seq) to (batch, seq, channels)
        x = x.permute(0, 2, 1)      # -> (32, 12, 16)
        
        # 3. Recurrent Sequence Modeling
        # lstm returns (output_seq, (hidden_state, cell_state))
        x, (h_n, c_n) = self.lstm(x) # x shape -> (32, 12, 32)
        
        # We only care about the last output in the sequence for prediction
        x = x[:, -1, :]             # -> (32, 32)
        
        # 4. Final Prediction Output 
        # (Assuming we matched the Linear layer out_features to something useful)
        # Note: in __init__, dense expects 5, but we have 32 here in the mock up.
        # This is just for structural representation.
        
        return x

if __name__ == "__main__":
    print("--- PYTORCH LAYER ARCHITECTURE SUMMARY ---")
    model = PyTorchLayerReference()
    print(model)
    
    # Create Dummy Time-Series Data (Batch: 1, Channels/Vars: 1, Timesteps: 24)
    dummy_input = torch.randn(1, 1, 24) 
    print(f"\nForward Pass Mock Input Shape: {dummy_input.shape}")
    
    try:
        output = model(dummy_input)
        print(f"Forward Pass Output Shape: {output.shape}")
        print("Model execution successful. All layers initialized correctly.")
    except Exception as e:
        print(f"Error during forward pass (expected if dimensions intentionally mismatched in mock): {e}")
