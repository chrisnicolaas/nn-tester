import json
import requests
import pandas as pd
import time
import os
import sys

# Directory setup
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
os.makedirs(DATA_DIR, exist_ok=True)
RAW_DATA_FILE = os.path.join(DATA_DIR, 'raw_nasa_data_py.json')

def log_debug(msg):
    print(msg)
    sys.stdout.flush()

def fetch_nasa_data():
    """Fetches 5 years of hourly solar data from NASA POWER API"""
    lat, lon = 12.52, -70.03
    params = "ALLSKY_SFC_SW_DWN"
    gran = "hourly"
    
    years = [2020, 2021, 2022, 2023, 2024]
    full_data = []

    log_debug(f"[NASA-PY] Initializing 5-year {gran} downlink for Lat: {lat}, Lon: {lon}...")
    start_time = time.time()

    for year in years:
        start = f"{year}0101"
        end = f"{year}1231"
        url = f"https://power.larc.nasa.gov/api/temporal/{gran}/point?parameters={params}&community=RE&longitude={lon}&latitude={lat}&start={start}&end={end}&format=JSON"

        try:
            log_debug(f"[NASA-PY] Fetching Year {year}...")
            res = requests.get(url)
            if res.status_code == 200:
                # The API returns data in a 'parameter' dictionary with timestamp keys
                # E.g., "2020010100": 12.5
                year_data = res.json()['properties']['parameter'][params]
                full_data.append(year_data)
                log_debug(f"[NASA-PY] Year {year} integrated.")
            else:
                log_debug(f"[NASA-PY Error] Year {year} returned status {res.status_code}")

            time.sleep(0.5) # Efficiency delay to avoid rate limits
        except Exception as e:
            log_debug(f"[NASA-PY Error] Exception in {year}: {str(e)}")

    fetch_duration = time.time() - start_time
    
    # Merge all year dictionaries into one
    merged_data = {}
    for d in full_data:
        merged_data.update(d)
        
    log_debug(f"[NASA-PY] Fetch Complete. Time taken: {fetch_duration:.2f} seconds. Points: {len(merged_data)}")
    
    # Save raw JSON backup
    with open(RAW_DATA_FILE, 'w') as f:
        json.dump({params: merged_data}, f)
        
    return merged_data, fetch_duration, params

def json_to_pandas(merged_data, params):
    """Converts the raw NASA JSON dictionary into a cleaned Pandas DataFrame"""
    log_debug("[NASA-PY] Converting JSON to Pandas DataFrame...")
    start_time = time.time()
    
    # Convert dict to items list: [('2020010100', 12.5), ...]
    df = pd.DataFrame(merged_data.items(), columns=['timestamp_str', params])
    
    # Parse the NASA timestamp format (YYYYMMDDHH)
    df['datetime'] = pd.to_datetime(df['timestamp_str'], format='%Y%m%d%H')
    
    # Set as index and drop string column
    df.set_index('datetime', inplace=True)
    df.drop('timestamp_str', axis=1, inplace=True)
    
    # Replace NASA missing value filler (-999.0) with NaN
    df.replace(-999.0, pd.NA, inplace=True)
    
    conversion_duration = time.time() - start_time
    log_debug(f"[NASA-PY] Pandas Conversion Complete. Time taken: {conversion_duration:.2f} seconds.")
    
    return df, conversion_duration

if __name__ == "__main__":
    log_debug("--- STARTING PYTHON DATA PIPELINE TEST ---")
    
    # Run pipeline
    raw_data, t_fetch, params = fetch_nasa_data()
    df, t_convert = json_to_pandas(raw_data, params)
    
    # Display Results
    total_time = t_fetch + t_convert
    log_debug("--- PIPELINE RESULTS ---")
    log_debug(f"Total Points: {len(df)}")
    log_debug(f"Fetch Time:     {t_fetch:.4f}s")
    log_debug(f"Convert Time:   {t_convert:.4f}s")
    log_debug(f"TOTAL EXECUTION:{total_time:.4f}s")
    log_debug("Dataframe Head:")
    log_debug(str(df.head()))
