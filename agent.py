import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import pickle
import logging
import textwrap
from datetime import datetime, timedelta
import random
import json
import base64

# Import configurations from config.py for a centralized management of parameters
import config

class PredictiveMaintenanceAgent:
    """
    The core intelligence for Falcontag's pharmaceutical asset health monitoring.
    This agent orchestrates the entire predictive maintenance pipeline: data
    ingestion, anomaly detection using an Autoencoder, condition classification,
    and the generation of comprehensive reports and an interactive dashboard.
    """
    def __init__(self):
        """
        Initializes the agent by loading all necessary configurations from
        config.py and setting up the environment for logging and output generation.
        Core data structures and models are initialized to None and will be
        populated during the pipeline execution.
        """
        self.logger = self._setup_logging()
        self.logger.info("Initializing Predictive Maintenance Agent...")
        
        # Load all paths and parameters from the central config file
        self.data_path = config.DATA_PATH
        self.output_dir = config.OUTPUTS_DIR
        self.models_dir = config.MODELS_DIR
        self.feature_columns = config.FEATURE_COLUMNS
        self.exclude_columns = config.EXCLUDE_COLUMNS
        # Using the HIDDEN_DIM_2 from the config as the latent dimension
        self.latent_dim = config.HIDDEN_DIM_2
        self.epochs = config.EPOCHS
        self.batch_size = config.BATCH_SIZE
        self.moderate_threshold_percentile = config.MODERATE_THRESHOLD_PERCENTILE
        self.severe_threshold_percentile = config.SEVERE_THRESHOLD_PERCENTILE
        self.condition_colors = config.CONDITION_COLORS
        self.plot_time_window_days = config.DASHBOARD_PLOT_TIME_WINDOW_DAYS
        
        # These will be dynamically calculated or configured
        self.top_anomaly_features_count = 5
        self.top_anomalous_containers_count = 5

        # Core components that will be populated later
        self.df = None  # The main DataFrame with all data and results
        self.df_features = None  # DataFrame of features for the model
        self.scaled_data = None  # NumPy array of scaled data
        self.scaler = None       # The MinMaxScaler instance
        self.autoencoder = None  # The Keras Autoencoder model
        self.reconstruction_errors = None # Array of overall reconstruction errors
        self.individual_reconstruction_errors_df = None # DataFrame of errors by sensor
        self.anomaly_thresholds = {}     # Dictionary to store calculated thresholds
        
        self._create_directories()
        self.logger.info("Agent initialization complete. Ready to run the pipeline.")

    def _setup_logging(self):
        """
        Configures the logging system. It ensures that logs are written to both a
        file for permanent records and to the console for real-time feedback.
        """
        logging.basicConfig(
            level=config.LOG_LEVEL,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(config.LOG_FILE),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)

    def _create_directories(self):
        """
        Ensures that all necessary output and model storage directories exist.
        If a directory is missing, it is created automatically.
        """
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, "plots"), exist_ok=True)
            os.makedirs(os.path.join(self.output_dir, "reports"), exist_ok=True)
            os.makedirs(self.models_dir, exist_ok=True)
            self.logger.info(f"All required directories are in place: {self.output_dir}, {self.models_dir}")
        except OSError as e:
            self.logger.critical(f"Failed to create necessary directories. Check file permissions. Error: {e}")
            raise

    def load_data(self):
        """
        Loads the raw sensor data from a CSV file. It performs critical
        initial data cleaning by converting the 'timestamp' column to a
        proper datetime format and setting it as the DataFrame index.
        """
        self.logger.info(f"Attempting to load sensor data from: {self.data_path}")
        if not os.path.exists(self.data_path):
            self.logger.critical(f"Data file not found at: {self.data_path}")
            raise FileNotFoundError(f"Data file missing. Please ensure '{os.path.basename(self.data_path)}' is in the 'data' folder.")
        
        try:
            self.df = pd.read_csv(self.data_path)
            self.df['timestamp'] = pd.to_datetime(self.df['timestamp'])
            self.df.set_index('timestamp', inplace=True)
            self.df.sort_index(inplace=True)
            self.logger.info(f"Sensor data loaded successfully. Shape: {self.df.shape}")
        except Exception as e:
            self.logger.critical(f"Failed to load or parse sensor data. Error: {e}", exc_info=True)
            raise

    def preprocess_data(self):
        """
        Prepares the data for the Autoencoder model by:
        1. Isolating feature columns from the raw data.
        2. Handling missing values using forward and backward filling.
        3. Scaling the data to a [0, 1] range using a `MinMaxScaler`.
        The scaler is saved and loaded to ensure consistent transformations.
        """
        self.logger.info("Initiating data preprocessing...")
        
        # Create a copy of the feature columns to work with
        self.df_features = self.df[self.feature_columns].copy()

        # Handle missing values
        na_count = self.df_features.isnull().sum().sum()
        if na_count > 0:
            self.logger.warning(f"Detected {na_count} missing data points. Filling with ffill/bfill.")
            self.df_features.ffill(inplace=True)
            self.df_features.bfill(inplace=True)
            # Drop any remaining NaN rows that couldn't be filled (e.g., all-NaN columns)
            self.df_features.dropna(inplace=True)
        
        # Load or fit a new MinMaxScaler
        scaler_path = config.SCALER_MODEL_PATH
        if os.path.exists(scaler_path):
            with open(scaler_path, 'rb') as f:
                self.scaler = pickle.load(f)
            self.logger.info(f"Loaded existing MinMaxScaler from {scaler_path}.")
        else:
            self.scaler = MinMaxScaler()
            self.scaler.fit(self.df_features)
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            self.logger.info(f"Trained and saved a new MinMaxScaler to {scaler_path}.")
        
        self.scaled_data = self.scaler.transform(self.df_features)
        self.logger.info("Data preprocessing complete: Features scaled to 0-1 range.")

    def _build_model(self, input_dim):
        """
        Constructs the Autoencoder's neural network architecture.
        It consists of an encoder to compress the data and a decoder to
        reconstruct it. The bottleneck (latent space) forces the model to
        learn the most important features of 'normal' data.
        """
        self.logger.info(f"Building Autoencoder model with {input_dim} features and a latent dimension of {self.latent_dim}.")
        input_layer = Input(shape=(input_dim,))
        
        # Encoder
        encoder = Dense(config.HIDDEN_DIM_1, activation="relu", name="encoder_layer_1")(input_layer)
        encoder = Dense(self.latent_dim, activation="relu", name="latent_space")(encoder)
        
        # Decoder
        decoder = Dense(config.HIDDEN_DIM_1, activation="relu", name="decoder_layer_1")(encoder)
        decoder = Dense(input_dim, activation="sigmoid", name="output_layer")(decoder)
        
        self.autoencoder = Model(inputs=input_layer, outputs=decoder, name="Pharmaceutical_Anomaly_Autoencoder")
        self.autoencoder.compile(optimizer='adam', loss='mse')
        self.logger.info("Autoencoder model architecture defined.")
        self.autoencoder.summary(print_fn=lambda x: self.logger.debug(x))

    def train_model(self):
        """
        Manages the Autoencoder training. It will load a pre-trained model
        if one exists, or build and train a new one if not. This prevents
        unnecessary retraining on every execution.
        """
        model_path = config.AUTOENCODER_MODEL_PATH
        if os.path.exists(model_path):
            try:
                self.autoencoder = load_model(model_path)
                self.logger.info(f"Successfully loaded a pre-trained model from {model_path}.")
            except Exception as e:
                self.logger.warning(f"Failed to load model: {e}. Building and training a new one.")
                self._train_new_model()
        else:
            self.logger.info("No pre-trained model found. Building and training a new one.")
            self._train_new_model()

    def _train_new_model(self):
        """
        Handles the actual training process of a new Autoencoder model.
        Uses `EarlyStopping` and `ModelCheckpoint` callbacks to ensure
        optimal training and to save the best-performing model.
        """
        self._build_model(self.scaled_data.shape[1])
        
        early_stopping = EarlyStopping(
            monitor='val_loss', patience=config.EPOCHS // 5, verbose=1,
            mode='min', restore_best_weights=True
        )
        model_path = config.AUTOENCODER_MODEL_PATH
        model_checkpoint = ModelCheckpoint(
            model_path, save_best_only=True,
            monitor='val_loss', mode='min', verbose=1
        )
        
        self.logger.info(f"Starting training for {self.epochs} epochs...")
        self.autoencoder.fit(
            self.scaled_data, self.scaled_data,
            epochs=self.epochs, batch_size=self.batch_size,
            shuffle=True, validation_split=0.2,
            callbacks=[early_stopping, model_checkpoint],
            verbose=1
        )
        self.logger.info("Autoencoder training finished.")

    def detect_anomalies(self):
        """
        Calculates reconstruction errors for all data points. This is the core
        anomaly detection step. It computes both the overall error and the
        individual error for each sensor, which is vital for root cause analysis.
        """
        self.logger.info("Performing anomaly detection...")
        reconstructions = self.autoencoder.predict(self.scaled_data, verbose=0)
        
        # Calculate individual feature errors (squared difference)
        self.individual_reconstruction_errors_df = pd.DataFrame(
            np.power(self.scaled_data - reconstructions, 2),
            index=self.df_features.index,
            columns=self.feature_columns
        )
        
        # Calculate the overall reconstruction error (mean of individual errors)
        self.reconstruction_errors = self.individual_reconstruction_errors_df.mean(axis=1).values

        # Determine dynamic anomaly thresholds based on percentiles
        self.anomaly_thresholds['moderate'] = np.percentile(self.reconstruction_errors, self.moderate_threshold_percentile)
        self.anomaly_thresholds['severe'] = np.percentile(self.reconstruction_errors, self.severe_threshold_percentile)
        
        self.logger.info(f"Anomaly detection complete. Moderate threshold: {self.anomaly_thresholds['moderate']:.4f}, Severe threshold: {self.anomaly_thresholds['severe']:.4f}.")

    def classify_conditions(self):
        """
        Applies the calculated anomaly thresholds to classify each data point's
        condition as 'Good', 'Moderate', or 'Severe'. It also integrates the
        individual sensor errors into the main DataFrame for reporting.
        """
        self.logger.info("Classifying equipment conditions...")
        self.df['reconstruction_error'] = self.reconstruction_errors
        self.df['condition'] = 'Good'
        self.df.loc[self.df['reconstruction_error'] > self.anomaly_thresholds['moderate'], 'condition'] = 'Moderate'
        self.df.loc[self.df['reconstruction_error'] > self.anomaly_thresholds['severe'], 'condition'] = 'Severe'
        
        # Merge individual feature errors into the main DataFrame
        error_prefixed_df = self.individual_reconstruction_errors_df.add_prefix('error_')
        self.df = self.df.merge(error_prefixed_df, left_index=True, right_index=True)
        self.logger.info("Conditions classified and individual sensor errors integrated.")

    def _get_top_anomalous_features_for_equipment(self, equipment_id, condition_type=None):
        """
        Helper method to identify the top N sensor features contributing most
        to anomalies for a specific piece of equipment.
        """
        eq_anomalies_df = self.df[self.df['equipment_id'] == equipment_id].copy()
        if condition_type:
            eq_anomalies_df = eq_anomalies_df[eq_anomalies_df['condition'] == condition_type]
        else:
            eq_anomalies_df = eq_anomalies_df[eq_anomalies_df['condition'].isin(['Moderate', 'Severe'])]

        if eq_anomalies_df.empty:
            return []
        
        error_cols = [col for col in eq_anomalies_df.columns if col.startswith('error_')]
        mean_individual_errors = eq_anomalies_df[error_cols].mean()
        sorted_errors = mean_individual_errors.sort_values(ascending=False)
        
        top_features = []
        for feature_error_col, value in sorted_errors.head(self.top_anomaly_features_count).items():
            original_feature_name = feature_error_col.replace('error_', '')
            top_features.append(f"{original_feature_name}: {value:.4f}")
        return top_features
    
    def _create_compliance_report(self):
        """
        Generates a detailed, professional-style compliance report in a text
        file. The report summarizes overall findings and provides specific,
        actionable insights for each anomalous container.
        """
        self.logger.info("Generating professional compliance report...")
        report_content = []
        
        # Header
        report_content.append("="*80)
        report_content.append("FALCONTAG - PREDICTIVE MAINTENANCE COMPLIANCE REPORT")
        report_content.append("="*80)
        report_content.append(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report_content.append("\n")

        # Summary Section
        total_records = len(self.df)
        total_anomalies = self.df[self.df['condition'].isin(['Moderate', 'Severe'])].shape[0]
        anomaly_percentage = (total_anomalies / total_records) * 100 if total_records > 0 else 0
        
        summary_text = (
            f"This report provides a summary of the predictive maintenance analysis "
            f"for all pharmaceutical assets. The analysis is based on sensor data "
            f"processed by a trained Autoencoder model to detect deviations from "
            f"normal operating conditions. A total of {total_records} data points were "
            f"analyzed, with {total_anomalies} ({anomaly_percentage:.2f}%) records "
            f"flagged as anomalous."
        )
        report_content.append(textwrap.fill(summary_text, width=80))
        report_content.append("\n")

        # Detailed Anomalous Containers Section
        report_content.append("="*80)
        report_content.append("DETAILED ANOMALOUS ASSET ANALYSIS")
        report_content.append("="*80)
        report_content.append("\n")

        # FIX: Reset the index before grouping to make 'timestamp' a column again
        anomalous_containers = self.df[self.df['condition'].isin(['Moderate', 'Severe'])].reset_index().groupby('equipment_id').agg(
            most_frequent_condition=('condition', lambda x: x.mode()[0]),
            last_timestamp=('timestamp', 'max'),
            anomaly_count=('equipment_id', 'count')
        ).sort_values(by='anomaly_count', ascending=False)
        
        if anomalous_containers.empty:
            report_content.append("No anomalous behavior detected in any container.")
        else:
            for equipment_id, row in anomalous_containers.iterrows():
                condition = row['most_frequent_condition']
                last_event = row['last_timestamp'].strftime('%Y-%m-%d %H:%M:%S')
                action = "Urgent attention required. Check within 2 days." if condition == 'Severe' else "Proactive check recommended. Schedule within 10 days."
                
                report_content.append(f"Container ID: {equipment_id}")
                report_content.append(f"  >  Current Condition: {condition}")
                report_content.append(f"  >  Last Anomalous Event: {last_event}")
                report_content.append(f"  >  Recommended Action: {action}")
                
                top_features = self._get_top_anomalous_features_for_equipment(equipment_id)
                if top_features:
                    report_content.append(f"  >  Top Contributing Factors:")
                    for feature in top_features:
                        report_content.append(f"    - {feature}")
                else:
                    report_content.append("  >  Top Contributing Factors: None specific identified.")
                report_content.append("\n" + "-"*80 + "\n")
        
        report_path = os.path.join(self.output_dir, "reports", config.COMPLIANCE_REPORT_FILE)
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(report_content))
        self.logger.info(f"Professional compliance report successfully saved to: {report_path}")

    def _get_report_data_url(self):
        """
        Reads the generated compliance report file and encodes its content
        as a base64 data URL, allowing it to be downloaded directly from the HTML.
        """
        report_path = os.path.join(self.output_dir, "reports", config.COMPLIANCE_REPORT_FILE)
        if not os.path.exists(report_path):
            self.logger.error(f"Compliance report not found at {report_path}. Cannot generate download link.")
            return "#"

        with open(report_path, "r", encoding="utf-8") as f:
            report_content = f.read()
        
        # Encode the content to base64
        encoded_content = base64.b64encode(report_content.encode('utf-8')).decode('utf-8')
        return f"data:text/plain;charset=utf-8;base64,{encoded_content}"

    def _get_logo_base64(self, logo_path, mime_type="image/png"):
        """
        Reads a logo file and encodes it as a base64 string.
        This is a robust way to embed images directly into the HTML dashboard.
        """
        if not os.path.exists(logo_path):
            self.logger.warning(f"Logo file not found at: {logo_path}. Skipping logo display.")
            return ""
        
        try:
            with open(logo_path, "rb") as f:
                logo_data = f.read()
            encoded_logo = base64.b64encode(logo_data).decode("utf-8")
            return f"data:{mime_type};base64,{encoded_logo}"
        except Exception as e:
            self.logger.error(f"Failed to encode logo file: {e}")
            return ""

    def generate_reports(self):
        """
        Orchestrates the generation of all final outputs: a CSV of anomalous
        records, a plot of condition counts, an interactive HTML dashboard,
        and a professional compliance report.
        """
        self.logger.info("Commencing report generation phase...")
        
        # 1. Generate and save a detailed CSV of anomalous records
        anomalies_df = self.df[self.df['condition'].isin(['Moderate', 'Severe'])].copy()
        anomalies_csv_path = os.path.join(self.output_dir, config.ANOMALIES_CSV_FILE)
        if not anomalies_df.empty:
            anomalies_df.reset_index(inplace=True)
            anomalies_df.to_csv(anomalies_csv_path, index=False)
            self.logger.info(f"Detailed anomaly report saved to: {anomalies_csv_path}")
        else:
            self.logger.info("No anomalies detected. Skipping CSV report generation.")

        # 2. Generate and save a plot of condition counts
        self._create_condition_count_plot()

        # 3. Generate and save the professional compliance report
        self._create_compliance_report()

        # 4. Generate and save the interactive HTML dashboard
        self._create_dashboard_html()
        
        self.logger.info("Report generation complete.")

    def _create_condition_count_plot(self):
        """Generates a bar chart of equipment conditions and saves it as an image."""
        try:
            plt.style.use('seaborn-v0_8-darkgrid')
            fig, ax = plt.subplots(figsize=(12, 6))
            condition_counts = self.df.groupby('equipment_id')['condition'].value_counts().unstack(fill_value=0)
            condition_counts = condition_counts.reindex(columns=['Good', 'Moderate', 'Severe'], fill_value=0)
            
            condition_counts.plot(kind='bar', stacked=True, color=self.condition_colors, ax=ax)
            ax.set_title('Condition Counts by Equipment ID', fontsize=16, color='white')
            ax.set_xlabel('Equipment ID', fontsize=12, color='white')
            ax.set_ylabel('Number of Records', fontsize=12, color='white')
            ax.tick_params(axis='x', colors='white')
            ax.tick_params(axis='y', colors='white')
            ax.set_facecolor('#1f2937')
            fig.patch.set_facecolor('#1f2937')
            ax.spines['bottom'].set_color('white')
            ax.spines['left'].set_color('white')
            ax.legend(facecolor='#1f2937', edgecolor='white', labelcolor='white')
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            plot_path = os.path.join(self.output_dir, "plots", config.CONDITION_COUNTS_PLOT_FILE)
            plt.savefig(plot_path, facecolor='#1f2937')
            plt.close(fig)
            self.logger.info(f"Condition counts plot saved to: {plot_path}")
        except Exception as e:
            self.logger.error(f"Failed to create condition count plot. Error: {e}")

    def _create_dashboard_html(self):
        """
        Generates a new, redesigned interactive Plotly HTML dashboard with a deep,
        immersive black and neon-green theme, as requested.
        """
        self.logger.info("Generating immersive Plotly dashboard HTML...")

        # --- LOGO INTEGRATION ---
        # Read the logo from the root folder and embed it as a base64 string.
        logo_data_b64 = self._get_logo_base64(config.LOGO_PATH)
        logo_html = f"""<img src="{logo_data_b64}" alt="Falcontag Logo" class="h-48 mb-4 mx-auto">"""
        # ------------------------

        # 1. Prepare data for the JavaScript side
        df_for_js = self.df.reset_index()
        df_for_js['timestamp'] = df_for_js['timestamp'].apply(lambda x: x.isoformat())
        
        data_dict = {
            "df": df_for_js.to_dict(orient='records'),
            "features": self.feature_columns,
            "thresholds": self.anomaly_thresholds,
            "plot_time_window_days": self.plot_time_window_days
        }

        df_json = json.dumps(data_dict)
        encoded_data = base64.b64encode(df_json.encode('utf-8')).decode('utf-8')
        
        report_data_url = self._get_report_data_url()

        # 2. Generate the dynamic HTML content for the summary cards
        summary_html_content = ""
        condition_summary = self.df.groupby('equipment_id')['condition'].value_counts().unstack(fill_value=0)
        for equipment_id, row in condition_summary.iterrows():
            total = row.sum()
            good_p = f"{(row.get('Good', 0)/total)*100:.1f}%" if total > 0 else "0%"
            mod_p = f"{(row.get('Moderate', 0)/total)*100:.1f}%" if total > 0 else "0%"
            sev_p = f"{(row.get('Severe', 0)/total)*100:.1f}%" if total > 0 else "0%"
            summary_html_content += f"""
                                <li class="text-gray-400">
                                    <span class="font-semibold text-green-400">{equipment_id}:</span> 
                                    <span class="text-green-500">Good: {good_p}</span>, 
                                    <span class="text-amber-500">Moderate: {mod_p}</span>, 
                                    <span class="text-red-500">Severe: {sev_p}</span>
                                </li>
            """
        
        # 3. Generate the HTML for the detailed anomalous container cards
        detailed_anomaly_html_content = ""
        anomalous_containers = self.df[self.df['condition'].isin(['Moderate', 'Severe'])].reset_index().groupby('equipment_id').agg(
            condition=('condition', lambda x: x.mode()[0]),
            anomaly_count=('equipment_id', 'count')
        ).sort_values(by='anomaly_count', ascending=False)
        
        if not anomalous_containers.empty:
            for equipment_id, row in anomalous_containers.iterrows():
                condition = row['condition']
                badge_color = 'bg-red-500' if condition == 'Severe' else 'bg-amber-500'
                text_color = 'text-red-500' if condition == 'Severe' else 'text-amber-500'
                action_text = 'Urgent attention required. Check within 2 days.' if condition == 'Severe' else 'Proactive check recommended. Schedule within 10 days.'
                
                top_features = self._get_top_anomalous_features_for_equipment(equipment_id)
                features_html = "".join([f'<li class="bg-gray-900 px-3 py-1 rounded-full text-sm font-medium text-gray-300 ring-1 ring-gray-700">{f}</li>' for f in top_features])

                detailed_anomaly_html_content += f"""
                    <div class="card-glass p-6 rounded-3xl shadow-xl hover:shadow-2xl transition-all duration-300 transform hover:scale-105" data-animate-on-scroll>
                        <div class="flex items-center justify-between mb-4 pb-2 border-b border-gray-700">
                            <h4 class="text-xl font-bold text-gray-200">Container ID: <span class="{text_color}">{equipment_id}</span></h4>
                            <span class="text-xs font-bold uppercase tracking-wider text-white {badge_color} px-3 py-1 rounded-full">{condition}</span>
                        </div>
                        <p class="text-sm font-semibold text-gray-400 mb-4">Action Required: <span class="text-gray-200">{action_text}</span></p>
                        <h5 class="text-md font-semibold text-gray-300 mb-2">Top Anomaly Contributors:</h5>
                        <ul class="flex flex-wrap gap-2">
                            {features_html if top_features else '<li class="text-gray-500 text-sm">No specific sensors identified.</li>'}
                        </ul>
                    </div>
                """
        else:
            detailed_anomaly_html_content = """
                <div class="card-glass p-8 rounded-3xl shadow-xl col-span-full text-center">
                    <p class="text-gray-400 text-lg">No containers are currently showing anomalous behavior. All good!</p>
                </div>
            """

        # 4. Define the full HTML template
        dashboard_html = f"""
        <!DOCTYPE html>
        <html lang="en" class="scroll-smooth">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Falcontag Predictive Maintenance Dashboard</title>
            <script src="https://cdn.tailwindcss.com"></script>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r134/three.min.js"></script>
            <script src="https://cdn.jsdelivr.net/npm/vanta@latest/dist/vanta.net.min.js"></script>
            <link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap">
            <style>
                :root {{
                    --neon-green: #1aff00;
                    --dark-bg: #0a0a0a;
                    --card-bg: #111827;
                }}
                body {{
                    font-family: 'Inter', sans-serif;
                    background-color: var(--dark-bg);
                    color: #d1d5db;
                    font-size: 16px;
                    
                    cursor: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32"><path d="M16 0L16 32M0 16L32 16" stroke="rgb(26, 255, 0)" stroke-width="1.5"/></svg>') 16 16, auto;
                }}
                h1, h2, h3, h4 {{
                    font-family: 'Inter', sans-serif;
                    font-weight: 700;
                }}
                .glass-button {{
                    background: rgba(26, 255, 0, 0.1);
                    backdrop-filter: blur(5px);
                    -webkit-backdrop-filter: blur(5px);
                    border: 1px solid rgba(26, 255, 0, 0.4);
                    box-shadow: 0 4px 16px 0 rgba(26, 255, 0, 0.3);
                }}
                .glass-button:hover {{
                    background: rgba(26, 255, 0, 0.2);
                    box-shadow: 0 0 20px 5px rgba(26, 255, 0, 0.5);
                }}

                .card-glass {{
                    background: var(--card-bg);
                    border: 1px solid rgba(26, 255, 0, 0.2);
                    box-shadow: 0 0 10px rgba(26, 255, 0, 0.1);
                }}
                .card-glass:hover {{
                    box-shadow: 0 0 25px 5px rgba(26, 255, 0, 0.2);
                }}

                ::-webkit-scrollbar {{ width: 8px; }}
                ::-webkit-scrollbar-track {{ background: #1a1a1a; border-radius: 10px; }}
                ::-webkit-scrollbar-thumb {{ background: #4b5563; border-radius: 10px; }}
                ::-webkit-scrollbar-thumb:hover {{ background: #6b7280; }}
                
                .animate-on-scroll-hidden {{
                    opacity: 0;
                    transform: translateY(30px);
                    transition: opacity 0.8s cubic-bezier(0.19, 1, 0.22, 1), transform 0.8s cubic-bezier(0.19, 1, 0.22, 1);
                }}
                .animate-on-scroll-visible {{
                    opacity: 1;
                    transform: translateY(0);
                }}
                .plotly-container {{
                    height: 400px;
                    width: 100%;
                }}

                @keyframes glowing-border {{
                    0% {{ border-color: rgba(26, 255, 0, 0.5); box-shadow: 0 0 5px rgba(26, 255, 0, 0.5); }}
                    50% {{ border-color: rgba(26, 255, 0, 1); box-shadow: 0 0 20px rgba(26, 255, 0, 1); }}
                    100% {{ border-color: rgba(26, 255, 0, 0.5); box-shadow: 0 0 5px rgba(26, 255, 0, 0.5); }}
                }}
                .glowing-border {{
                    animation: glowing-border 3s ease-in-out infinite;
                }}
            </style>
        </head>
        <body class="bg-black text-gray-200">

            <div class="max-w-7xl mx-auto space-y-12 p-6 sm:p-10">

                <header class="flex flex-col items-center p-8 rounded-3xl">
                    <div class="w-full text-center flex flex-col items-center">
                            <div class="glowing-border bg-gray-950 border-2 rounded-xl p-8 shadow-2xl hover:shadow-green-500/50 transition-shadow duration-300">
                                {logo_html}
                                <pre class="text-center text-green-400 text-3xl md:text-4xl lg:text-5xl whitespace-pre-wrap break-words tracking-widest mt-4">FALCONTAG PREDICTIVE MAINTENANCE DASHBOARD</pre>
                            </div>
                    </div>
                </header>

                <nav class="flex flex-wrap justify-center space-x-2 sm:space-x-4 p-4 bg-gray-900 rounded-full shadow-lg" data-animate-on-scroll>
                    <a href="#summary" class="glass-button text-green-400 font-semibold px-6 py-3 rounded-full transition-transform hover:scale-105">Summary</a>
                    <a href="#anomalies-list" class="glass-button text-green-400 font-semibold px-6 py-3 rounded-full transition-transform hover:scale-105">Anomalies</a>
                    <a href="#plots" class="glass-button text-green-400 font-semibold px-6 py-3 rounded-full transition-transform hover:scale-105">Plots</a>
                    <a id="download-report-btn" href="{report_data_url}" download="falcontag_compliance_report.txt" class="glass-button text-green-400 font-semibold px-6 py-3 rounded-full transition-transform hover:scale-105 cursor-pointer">Get Report</a>
                </nav>

                <main class="space-y-12">
                    <h2 class="text-center text-5xl font-extrabold text-white mt-12 mb-8" data-animate-on-scroll>Asset Health Monitoring</h2>
                    <p class="text-center text-lg text-gray-400 max-w-3xl mx-auto" data-animate-on-scroll>
                        This portal provides a high-fidelity, real-time overview of your asset's operational health. Deviations from normal
                        conditions are flagged with precision, enabling proactive intervention and minimizing downtime.
                    </p>

                    <section id="summary" class="grid md:grid-cols-2 gap-8">
                        <div class="card-glass p-8 rounded-3xl shadow-xl hover:shadow-2xl transition-shadow duration-300" data-animate-on-scroll>
                            <h3 class="text-2xl font-bold text-gray-200 mb-6 border-b-2 border-green-500 pb-2">Condition Overview</h3>
                            <ul class="text-lg space-y-3 text-gray-400">
                                {summary_html_content}
                            </ul>
                        </div>
                        
                        <div class="card-glass p-8 rounded-3xl shadow-xl hover:shadow-2xl transition-shadow duration-300" data-animate-on-scroll>
                            <h3 class="text-2xl font-bold text-gray-200 mb-6 border-b-2 border-green-500 pb-2">Top Anomalous Containers</h3>
                            <p class="text-sm text-gray-500 mb-4">Sorted by number of anomalous events.</p>
                            <ul class="text-lg space-y-2">
                                {detailed_anomaly_html_content}
                            </ul>
                        </div>
                    </section>
                    
                    <section id="anomalies-list" class="space-y-8">
                        <h3 class="text-4xl font-bold text-green-400 text-center mb-6" data-animate-on-scroll>Detailed Anomaly Report</h3>
                        <p class="text-center text-gray-400 text-lg max-w-3xl mx-auto" data-animate-on-scroll>
                            This section details the specific containers flagged for attention, along with an overview of the most likely contributing sensors.
                        </p>
                        <div class="grid md:grid-cols-2 lg:grid-cols-3 gap-6">
                            {detailed_anomaly_html_content}
                        </div>
                    </section>


                    <section id="plots" class="space-y-8">
                        <h3 class="text-4xl font-bold text-green-400 text-center mb-6" data-animate-on-scroll>Visual Insights</h3>
                        <div class="card-glass p-8 rounded-3xl shadow-xl" data-animate-on-scroll>
                            <h4 class="text-2xl font-bold text-gray-200 mb-6 border-b-2 border-green-500 pb-2">Overall Asset Health Trend</h4>
                            <div id="reconstructionErrorPlot" class="h-96 w-full plotly-container"></div>
                        </div>

                        <div class="card-glass p-8 rounded-3xl shadow-xl" data-animate-on-scroll>
                            <h4 class="text-2xl font-bold text-gray-200 mb-6 border-b-2 border-green-500 pb-2">Anomalous Events (Last {self.plot_time_window_days} Days)</h4>
                            <div id="detailedAnomaliesPlot" class="h-96 w-full plotly-container"></div>
                        </div>
                    </section>
                </main>

                <footer class="text-center text-gray-500 pt-10 mt-12 border-t border-gray-700" data-animate-on-scroll>
                    <p>&copy; {datetime.now().year} Falcontag. All rights reserved. | Deployed by the Predictive Maintenance AI Agent</p>
                </footer>

            </div>

            <script>
                document.addEventListener('DOMContentLoaded', function() {{
                    // Initialize Vanta.js background effect
                    VANTA.NET({{
                        el: "body",
                        mouseControls: true,
                        touchControls: true,
                        gyroControls: false,
                        minHeight: 200.00,
                        minWidth: 200.00,
                        scale: 1.00,
                        scaleMobile: 1.00,
                        color: 0x59a94d,
                        maxDistance: 24.00
                    }});

                    const encodedData = `{encoded_data}`;
                    const decodedData = atob(encodedData);
                    const parsedData = JSON.parse(decodedData);

                    const df = parsedData.df;
                    const thresholds = parsedData.thresholds;
                    const plotTimeWindowDays = parsedData.plot_time_window_days;

                    function plotReconstructionError(plotId, data) {{
                        const goodData = data.filter(d => d.condition === 'Good');
                        const moderateData = data.filter(d => d.condition === 'Moderate');
                        const severeData = data.filter(d => d.condition === 'Severe');

                        const layout = {{
                            title: {{
                                text: 'Overall Reconstruction Error over Time',
                                font: {{ color: '#e5e7eb' }}
                            }},
                            xaxis: {{
                                title: 'Timestamp',
                                gridcolor: '#4b5563',
                                showgrid: true,
                                zeroline: false,
                                tickfont: {{ color: '#9ca3af' }}
                            }},
                            yaxis: {{
                                title: 'Reconstruction Error',
                                range: [0, Math.max(Math.max(...data.map(d => d.reconstruction_error)), thresholds.severe) * 1.1],
                                gridcolor: '#4b5563',
                                showgrid: true,
                                zeroline: false,
                                tickfont: {{ color: '#9ca3af' }}
                            }},
                            plot_bgcolor: '#111827',
                            paper_bgcolor: '#111827',
                            legend: {{
                                font: {{ color: '#e5e7eb' }},
                                bgcolor: '#111827'
                            }},
                            shapes: [
                                {{
                                    type: 'line',
                                    xref: 'paper',
                                    x0: 0,
                                    x1: 1,
                                    y0: thresholds.severe,
                                    y1: thresholds.severe,
                                    line: {{
                                        color: '#ef4444',
                                        width: 2,
                                        dash: 'dash'
                                    }}
                                }},
                                {{
                                    type: 'line',
                                    xref: 'paper',
                                    x0: 0,
                                    x1: 1,
                                    y0: thresholds.moderate,
                                    y1: thresholds.moderate,
                                    line: {{
                                        color: '#f59e0b',
                                        width: 2,
                                        dash: 'dash'
                                    }}
                                }}
                            ],
                            annotations: [
                                {{
                                    xref: 'paper',
                                    yref: 'y',
                                    x: 0.05,
                                    y: thresholds.severe,
                                    text: 'Severe Threshold',
                                    showarrow: false,
                                    xanchor: 'left',
                                    yanchor: 'bottom',
                                    font: {{ color: '#ef4444', size: 12, weight: 'bold' }}
                                }},
                                {{
                                    xref: 'paper',
                                    yref: 'y',
                                    x: 0.05,
                                    y: thresholds.moderate,
                                    text: 'Moderate Threshold',
                                    showarrow: false,
                                    xanchor: 'left',
                                    yanchor: 'bottom',
                                    font: {{ color: '#f59e0b', size: 12, weight: 'bold' }}
                                }}
                            ]
                        }};

                        const traces = [
                            {{
                                x: goodData.map(d => d.timestamp),
                                y: goodData.map(d => d.reconstruction_error),
                                mode: 'markers',
                                name: 'Good',
                                marker: {{ color: '#22c55e', size: 4 }},
                                type: 'scatter'
                            }},
                            {{
                                x: moderateData.map(d => d.timestamp),
                                y: moderateData.map(d => d.reconstruction_error),
                                mode: 'markers',
                                name: 'Moderate',
                                marker: {{ color: '#f59e0b', size: 6, symbol: 'diamond' }},
                                type: 'scatter'
                            }},
                            {{
                                x: severeData.map(d => d.timestamp),
                                y: severeData.map(d => d.reconstruction_error),
                                mode: 'markers',
                                name: 'Severe',
                                marker: {{ color: '#ef4444', size: 8, symbol: 'star' }},
                                type: 'scatter'
                            }}
                        ];

                        Plotly.newPlot(plotId, traces, layout, {{responsive: true}});
                    }}

                    function plotDetailedAnomalies(plotId, data) {{
                        const now = new Date();
                        const cutoffDate = new Date(now.setDate(now.getDate() - plotTimeWindowDays));
                        const recentAnomalies = data.filter(d => new Date(d.timestamp) >= cutoffDate && d.condition !== 'Good');
                        
                        if (recentAnomalies.length === 0) {{
                            const layout = {{
                                title: {{
                                    text: `Anomalous Events over the Last ${{plotTimeWindowDays}} Days`,
                                    font: {{ color: '#1aff00' }}
                                }},
                                xaxis: {{ title: '', showgrid: false, zeroline: false, tickfont: {{ color: '#9ca3af' }} }},
                                yaxis: {{ 
                                    title: 'Reconstruction Error', 
                                    range: [0, thresholds.severe * 1.5],
                                    showgrid: false, 
                                    zeroline: false, 
                                    tickfont: {{ color: '#9ca3af' }}
                                }},
                                plot_bgcolor: '#111827',
                                paper_bgcolor: '#111827',
                                annotations: [
                                    {{
                                        text: 'No anomalous events detected in this period.',
                                        xref: 'paper',
                                        yref: 'paper',
                                        x: 0.5,
                                        y: 0.5,
                                        showarrow: false,
                                        font: {{ color: '#1aff00', size: 24, family: 'Inter' }}
                                    }}
                                ]
                            }};
                            Plotly.newPlot(plotId, [], layout, {{responsive: true}});
                            return;
                        }}

                        const layout = {{
                            title: {{
                                text: `Anomalous Events over the Last ${{plotTimeWindowDays}} Days`,
                                font: {{ color: '#1aff00' }}
                            }},
                            xaxis: {{
                                title: 'Timestamp',
                                gridcolor: '#4b5563',
                                showgrid: true,
                                zeroline: false,
                                tickfont: {{ color: '#9ca3af' }}
                            }},
                            yaxis: {{
                                title: 'Reconstruction Error',
                                range: [0, Math.max(...recentAnomalies.map(d => d.reconstruction_error)) * 1.1],
                                gridcolor: '#4b5563',
                                showgrid: true,
                                zeroline: false,
                                tickfont: {{ color: '#9ca3af' }}
                            }},
                            plot_bgcolor: '#111827',
                            paper_bgcolor: '#111827',
                            legend: {{
                                font: {{ color: '#e5e7eb' }},
                                bgcolor: '#111827'
                            }},
                            shapes: [
                                {{
                                    type: 'line',
                                    xref: 'paper',
                                    x0: 0,
                                    x1: 1,
                                    y0: thresholds.severe,
                                    y1: thresholds.severe,
                                    line: {{
                                        color: '#ef4444',
                                        width: 2,
                                        dash: 'dash'
                                    }}
                                }},
                                {{
                                    type: 'line',
                                    xref: 'paper',
                                    x0: 0,
                                    x1: 1,
                                    y0: thresholds.moderate,
                                    y1: thresholds.moderate,
                                    line: {{
                                        color: '#f59e0b',
                                        width: 2,
                                        dash: 'dash'
                                    }}
                                }}
                            ],
                            annotations: [
                                {{
                                    xref: 'paper',
                                    yref: 'y',
                                    x: 0.05,
                                    y: thresholds.severe,
                                    text: 'Severe',
                                    showarrow: false,
                                    xanchor: 'left',
                                    yanchor: 'bottom',
                                    font: {{ color: '#ef4444' }}
                                }},
                                {{
                                    xref: 'paper',
                                    yref: 'y',
                                    x: 0.05,
                                    y: thresholds.moderate,
                                    text: 'Moderate',
                                    showarrow: false,
                                    xanchor: 'left',
                                    yanchor: 'bottom',
                                    font: {{ color: '#f59e0b' }}
                                }}
                            ]
                        }};

                        const traces = Object.keys(parsedData.df.reduce((acc, curr) => {{
                            if (curr.condition !== 'Good') {{ acc[curr.equipment_id] = true; }}
                            return acc;
                        }}, {{}})).map(eqId => {{
                            const eqData = recentAnomalies.filter(d => d.equipment_id === eqId);
                            if (eqData.length > 0) {{
                                return {{
                                    x: eqData.map(d => d.timestamp),
                                    y: eqData.map(d => d.reconstruction_error),
                                    mode: 'markers',
                                    name: eqId,
                                    marker: {{
                                        color: eqData[0].condition === 'Severe' ? '#ef4444' : '#f59e0b',
                                        size: eqData[0].condition === 'Severe' ? 8 : 6
                                    }},
                                    type: 'scatter'
                                }};
                            }}
                        }}).filter(Boolean);

                        Plotly.newPlot(plotId, traces, layout, {{responsive: true}});
                    }}

                    plotReconstructionError('reconstructionErrorPlot', df);
                    plotDetailedAnomalies('detailedAnomaliesPlot', df);


                    const observer = new IntersectionObserver((entries) => {{
                        entries.forEach(entry => {{
                            if (entry.isIntersecting) {{
                                entry.target.classList.add('animate-on-scroll-visible');
                                entry.target.classList.remove('animate-on-scroll-hidden');
                            }} else {{
                                entry.target.classList.remove('animate-on-scroll-visible');
                                entry.target.classList.add('animate-on-scroll-hidden');
                            }}
                        }});
                    }}, {{ threshold: 0.1 }});

                    document.querySelectorAll('[data-animate-on-scroll]').forEach(el => {{
                        el.classList.add('animate-on-scroll-hidden');
                        observer.observe(el);
                    }});
                }});
            </script>
        </body>
        </html>
        """

        # 5. Save the final HTML file
        dashboard_path = os.path.join(self.output_dir, config.DASHBOARD_HTML_FILE)
        with open(dashboard_path, 'w', encoding='utf-8') as f:
            f.write(dashboard_html)
        self.logger.info(f"Interactive dashboard HTML successfully saved to: {dashboard_path}")


    def run(self):
        """
        Orchestrates the entire predictive maintenance pipeline from data loading
        to final report generation.
        """
        self.logger.info("Agent pipeline started.")
        self.load_data()
        self.preprocess_data()
        self.train_model()
        self.detect_anomalies()
        self.classify_conditions()
        self.generate_reports()
        self.logger.info("Agent pipeline finished. Outputs are available in the 'outputs' directory.")


if __name__ == "__main__":
    agent = PredictiveMaintenanceAgent()
    agent.run()
