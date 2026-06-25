import sys
import json
import requests
import pandas as pd
import subprocess
import os
import time

def log_debug(msg):
    print(msg, flush=True)

def fetch_nasa_data_batched(config):
    # Get coordinates from config if available, fallback to Aruba
    lat = config.get('lat', 12.52)
    lon = config.get('lon', -70.03)
    target = config.get('target', 'ALLSKY_SFC_SW_DWN')
    inputs = config.get('inputs', [])
    gran = config.get('granularity', 'hourly')
    
    all_needed = list(set(inputs + [target]))
    params_str = ",".join(all_needed)
    
    years = [2020, 2021, 2022, 2023, 2024]
    full_df = pd.DataFrame()

    log_debug(f"[NASA] Initializing 5-year {gran} downlink for {lat}, {lon}...")

    for year in years:
        start = f"{year}0101"
        end = f"{year}1231"
        url = f"https://power.larc.nasa.gov/api/temporal/{gran}/point?parameters={params_str}&community=RE&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON"
        
        try:
            log_debug(f"[NASA] Syncing Batch {year}...")
            res = requests.get(url)
            if res.status_code == 200:
                data = res.json()
                year_df = pd.DataFrame(data['properties']['parameter'])
                full_df = pd.concat([full_df, year_df])
                log_debug(f"[NASA] Batch {year} integrated. Points: {len(year_df)}")
            else:
                log_debug(f"[NASA Error] Batch {year} rejected: Status {res.status_code}")
            time.sleep(0.5)
        except Exception as e:
            log_debug(f"[NASA Error] Exception in {year}: {str(e)}")

    return full_df.to_dict(orient='list')

def dispatch_to_specialist(data, config):
    framework = config.get('framework', 'pytorch').lower()
    if framework == 'tensorflow': framework = 'keras'
    if framework == 'pytorch': framework = 'torch'
    
    arch = config.get('architecture', 'cnn_lstm').lower()
    
    log_debug(f"[System] Spawning Specialist: {framework.upper()} {arch.upper()}...")
    
    # 1. SAVE DATA TO HANDOFF FILE
    handoff_path = os.path.join(os.path.dirname(__file__), 'data', 'handoff.json')
    with open(handoff_path, 'w') as f:
        json.dump({"data": data, "config": config}, f)
    
    script_name = f"{framework}_{arch}.py"
    script_path = os.path.join(os.path.dirname(__file__), 'models', script_name)
    
    if not os.path.exists(script_path):
        log_debug(f"[Warning] Specialized script {script_name} not found. checking legacy maps...")
        script_map = {'cnn_lstm': 'models/cnn_lstm.py', 'mlp': 'models/mlp_deep.py'}
        script_path = os.path.join(os.path.dirname(__file__), script_map.get(arch, 'models/cnn_lstm.py'))

    log_debug(f" > Path: {os.path.basename(script_path)}")
    
    # START PROCESS
    process = subprocess.Popen(
        [sys.executable, script_path, handoff_path],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    result_json = None
    for line in process.stdout:
        line = line.rstrip('\n')
        if not line: continue
        if line.startswith('{'):
            try:
                result_json = json.loads(line)
            except:
                log_debug(line)
        else:
            log_debug(line)

    process.wait()
    return result_json

if __name__ == "__main__":
    try:
        config = {}
        if len(sys.argv) > 1:
            config = json.loads(sys.argv[1])
        
        # 1. Lab-Specific Verification/Fetch Phase
        lab = 'solar' if 'ALLSKY' in config.get('target', '') else 'wind'
        data_filename = f'current_dataset_{lab}.json'
        data_path = os.path.join(os.path.dirname(__file__), 'data', data_filename)
        data = {}
        
        if os.path.exists(data_path):
            log_debug(f"[Integrity] Reading {lab.upper()} source: {data_filename}")
            try:
                with open(data_path, 'r') as f:
                    data = json.load(f)
                
                # REFINED DEPTH DETECTION
                depth = 0
                if isinstance(data, dict):
                    for v in data.values():
                        if hasattr(v, '__len__') and not isinstance(v, (str, bytes)):
                            depth = len(v)
                            break
                
                if depth < 100:
                    log_debug(f"[Integrity Warning] Shallow {lab.upper()} dataset detected ({depth} points). Triggering fresh NASA fetch...")
                    data = fetch_nasa_data_batched(config)
                    with open(data_path, 'w') as f: json.dump(data, f)
                else:
                    log_debug(f"[Integrity] Depth verified: {depth} steps.")
            except Exception as e:
                log_debug(f"[Integrity Error] Read failed: {str(e)}")
                data = fetch_nasa_data_batched(config)
                with open(data_path, 'w') as f: json.dump(data, f)
        else:
            log_debug(f"[Uplink] No local {lab.upper()} dataset found. Fetching from NASA...")
            data = fetch_nasa_data_batched(config)
            # Cache it
            with open(data_path, 'w') as f: json.dump(data, f)

        # 2. Specialist Dispatch
        result = dispatch_to_specialist(data, config)
        
        # 3. Date Synthesis (Specialists return values, Orchestrator provides Timeline)
        if result and 'forecast_values' in result and not result.get('forecast_dates'):
            log_debug("[System] Synthesizing Forecast Timeline...")
            # We assume the forecast corresponds to the end of the input data (the test set)
            # Find any column to get keys
            first_key = list(data.keys())[0]
            total_points = len(data[first_key])
            forecast_len = len(result['forecast_values'])
            
            # The test set is the last forecast_len points of the original data
            # We need to find the keys (dates) for those points
            # This is complex because NASA keys are strings like '2020010100'
            # For now, let's just use indices or relative offsets if we can't find keys
            result['forecast_dates'] = list(range(total_points - forecast_len, total_points))
            log_debug(f" > Timeline generated: {forecast_len} steps.")

        if result:
            log_debug(f"[Success] Specialist Payload size: {len(str(result))} chars.")
            if 'forecast_values' in result:
                log_debug(f" > Forecast Depth: {len(result['forecast_values'])} samples.")
        
        print(json.dumps(result))
        
    except Exception as e:
        import traceback
        log_debug(f"[CRITICAL] Orchestrator Failure: {str(e)}")
        print(json.dumps({"error": str(e), "trace": traceback.format_exc()}))
