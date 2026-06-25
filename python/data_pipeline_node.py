import sys
import json
import pandas as pd
import time

def log_debug(msg):
    print(msg)
    sys.stdout.flush()

def process_incoming_json():
    """Reads JSON from stdin, parses it, and converts to Pandas."""
    log_debug("[NASA-NODE] Waiting for JSON from Node.js (via stdin)...")
    
    # Track when Python starts receiving/parsing the string
    start_receive_time = time.time()
    
    try:
        # Read the entirety of standard input
        raw_input = sys.stdin.read()
        log_debug(f"[NASA-NODE] Received {len(raw_input)} bytes from stdin.")
        
        # Parse the JSON string
        data = json.loads(raw_input)
        
        parse_duration = time.time() - start_receive_time
        log_debug(f"[NASA-NODE] JSON Parsing Complete. Time taken: {parse_duration:.4f} seconds.")
        
        # The data format expected from JS is now a direct dictionary of { timestamp: value }
        if not data:
            log_debug("[NASA-NODE Error] Empty JSON payload received.")
            return
            
        # Svelte now sends just the dates, we can't extract the param name easily, so default it
        params_name = "TARGET_GHI"
        time_series_data = data
        
        log_debug("[NASA-NODE] Converting to Pandas DataFrame...")
        start_convert_time = time.time()
        
        # Convert to Pandas
        df = pd.DataFrame(time_series_data.items(), columns=['timestamp_str', params_name])
        
        # Determine format based on timestamp string length (8 for daily, 10 for hourly)
        sample_timestamp = str(df['timestamp_str'].iloc[0])
        time_format = '%Y%m%d%H' if len(sample_timestamp) == 10 else '%Y%m%d'
        
        df['datetime'] = pd.to_datetime(df['timestamp_str'], format=time_format)
        
        df.set_index('datetime', inplace=True)
        df.drop('timestamp_str', axis=1, inplace=True)
        df.replace(-999.0, pd.NA, inplace=True)
        
        convert_duration = time.time() - start_convert_time
        total_time = parse_duration + convert_duration
        
        log_debug(f"[NASA-NODE] Pandas Conversion Complete. Time taken: {convert_duration:.4f} seconds.")
        log_debug("--- PIPELINE RESULTS (PYTHON SIDE) ---")
        log_debug(f"Total Points: {len(df)}")
        log_debug(f"Parse Time:   {parse_duration:.4f}s")
        log_debug(f"Convert Time: {convert_duration:.4f}s")
        log_debug(f"TOTAL EXEC:{total_time:.4f}s")
        log_debug("Dataframe Head:")
        log_debug(str(df.head()))
        
    except Exception as e:
        log_debug(f"[NASA-NODE Error] Failed to process JSON: {str(e)}")

if __name__ == "__main__":
    process_incoming_json()
