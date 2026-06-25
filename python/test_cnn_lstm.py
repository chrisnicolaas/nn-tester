import json
import subprocess
import os

# 1. Define a Mock Payload simulating what brain.py sends
mock_payload = {
    "data": {
        "ALLSKY_SFC_SW_DWN": [5.2, 4.8, 6.1, 5.9, 4.2], # Mock GHI values
        "T2M": [28.5, 29.1, 27.8, 28.2, 29.5]
    },
    "config": {
        "target": "ALLSKY_SFC_SW_DWN",
        "architecture": "cnn_lstm",
        "inputs": ["T2M"]
    }
}

def run_test():
    print("--- INITIATING CNN-LSTM COMPONENT TEST ---")
    
    script_path = os.path.join(os.path.dirname(__file__), 'models/cnn_lstm.py')
    payload_str = json.dumps(mock_payload)
    
    # 2. Spawn the specialist exactly how the orchestrator does
    process = subprocess.Popen(
        ['python', script_path, payload_str],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    stdout, stderr = process.communicate()
    
    if stderr:
        print("[FAIL] Specialist encountered an error:")
        print(stderr)
    else:
        print("[SUCCESS] Result from CNN-LSTM Specialist:")
        print(json.dumps(json.loads(stdout), indent=4))
    
    print("--- TEST COMPLETE ---")

if __name__ == "__main__":
    run_test()
