# config.py

import os
from datetime import datetime

# --- Base Directory Settings ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# --- Data Settings ---
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_FILE = 'pharmaceutical_sensor_data_v2.csv'
DATA_PATH = os.path.join(DATA_DIR, RAW_DATA_FILE)

# Columns to use for training the Autoencoder
FEATURE_COLUMNS = [
    'temperature_celsius', 'humidity_percent', 'vibration_g',
    'door_open_time_sec', 'power_consumption_watts',
    'airflow_rate_cfm', 'internal_pressure_kpa',
    'shock_events_count', 'gps_signal_quality', 'door_cycles'
]
EXCLUDE_COLUMNS = ['timestamp', 'equipment_id']

# --- Model Settings ---
MODELS_DIR = os.path.join(BASE_DIR, 'models')
AUTOENCODER_MODEL_NAME = 'autoencoder_model.h5'
SCALER_MODEL_NAME = 'scaler.pkl'
AUTOENCODER_MODEL_PATH = os.path.join(MODELS_DIR, AUTOENCODER_MODEL_NAME)
SCALER_MODEL_PATH = os.path.join(MODELS_DIR, SCALER_MODEL_NAME)

# Autoencoder Architecture
INPUT_DIM = len(FEATURE_COLUMNS)
HIDDEN_DIM_1 = 8
HIDDEN_DIM_2 = 4  # The bottleneck layer in the autoencoder
EPOCHS = 50       
BATCH_SIZE = 32   

# --- Anomaly Detection Thresholds ---
MODERATE_THRESHOLD_PERCENTILE = 90
SEVERE_THRESHOLD_PERCENTILE = 99.5

# --- Output Settings ---
OUTPUTS_DIR = os.path.join(BASE_DIR, 'outputs')
DASHBOARD_HTML_FILE = 'falcontag_dashboard.html'
ANOMALIES_CSV_FILE = 'anomalies_detected_detailed.csv'
CONDITION_COUNTS_PLOT_FILE = 'condition_counts_by_equipment.png'
COMPLIANCE_REPORT_FILE = 'falcontag_compliance_report.txt'

# --- Logging Settings ---
LOG_FILE = os.path.join(BASE_DIR, 'falcontag_agent.log')
LOG_LEVEL = 'INFO'

# --- Dashboard & Report Plotting/Display Settings ---
# Logo Settings
LOGO_FILE_NAME = '1000001978-1024x682.png'
LOGO_PATH = os.path.join(BASE_DIR, LOGO_FILE_NAME)

# Colors for the conditions on the dashboard
CONDITION_COLORS = {
    'Good': '#388E3C',      # Darker Green
    'Moderate': '#FBC02D',  # Amber
    'Severe': '#D32F2F'     # Red
}
# Time window for displaying detailed condition plots on dashboard (e.g., last 30 days)
DASHBOARD_PLOT_TIME_WINDOW_DAYS = 30

# --- Dummy Data Generation Settings ---
NUM_EQUIPMENT = 10
DAYS_OF_DATA = 30
MIN_ANOMALY_EQUIPMENT = 2
