# train.py

import pandas as pd
import numpy as np
import os
import pickle
import logging
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Import configurations from config.py for a centralized management of parameters
import config

# --- Setup Logging ---
# This is a simplified logging setup for the training script
logging.basicConfig(
    level=config.LOG_LEVEL,
    format='%(asctime)s - %(levelname)ss - %(message)s'
)
logger = logging.getLogger(__name__)

def load_data():
    """Loads and returns the raw sensor data from a CSV file."""
    logger.info(f"Loading sensor data from: {config.DATA_PATH}")
    if not os.path.exists(config.DATA_PATH):
        logger.critical(f"Data file not found at: {config.DATA_PATH}")
        raise FileNotFoundError(f"Data file missing. Ensure '{os.path.basename(config.DATA_PATH)}' is in the 'data' folder.")
    
    try:
        df = pd.read_csv(config.DATA_PATH)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df.set_index('timestamp', inplace=True)
        df.sort_index(inplace=True)
        logger.info(f"Sensor data loaded successfully. Shape: {df.shape}")
        return df
    except Exception as e:
        logger.critical(f"Failed to load or parse sensor data. Error: {e}")
        raise

def preprocess_data(df):
    """
    Prepares the data for the Autoencoder model by handling missing values
    and scaling the data using a `MinMaxScaler`.
    The scaler is saved to ensure consistent transformations in the agent.
    """
    logger.info("Initiating data preprocessing...")
    
    df_features = df[config.FEATURE_COLUMNS].copy()

    # Handle missing values
    na_count = df_features.isnull().sum().sum()
    if na_count > 0:
        logger.warning(f"Detected {na_count} missing data points. Filling with ffill/bfill.")
        df_features.ffill(inplace=True)
        df_features.bfill(inplace=True)
        df_features.dropna(inplace=True)

    # Create and save a new MinMaxScaler
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df_features)

    # Ensure the models directory exists
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(config.SCALER_MODEL_PATH, 'wb') as f:
        pickle.dump(scaler, f)
    
    logger.info(f"Trained and saved MinMaxScaler to {config.SCALER_MODEL_PATH}.")
    logger.info("Data preprocessing complete: Features scaled to 0-1 range.")
    return scaled_data

def build_autoencoder(input_dim):
    """
    Constructs the Autoencoder's neural network architecture.
    """
    logger.info(f"Building Autoencoder model with {input_dim} features and a latent dimension of {config.HIDDEN_DIM_2}.")
    input_layer = Input(shape=(input_dim,))
    
    # Encoder
    encoder = Dense(config.HIDDEN_DIM_1, activation="relu", name="encoder_layer_1")(input_layer)
    encoder = Dense(config.HIDDEN_DIM_2, activation="relu", name="latent_space")(encoder)
    
    # Decoder
    decoder = Dense(config.HIDDEN_DIM_1, activation="relu", name="decoder_layer_1")(encoder)
    decoder = Dense(input_dim, activation="sigmoid", name="output_layer")(decoder)
    
    autoencoder = Model(inputs=input_layer, outputs=decoder, name="Pharmaceutical_Anomaly_Autoencoder")
    autoencoder.compile(optimizer='adam', loss='mse')
    logger.info("Autoencoder model architecture defined.")
    return autoencoder

def train_model(autoencoder, scaled_data):
    """
    Handles the training process of the Autoencoder model.
    """
    early_stopping = EarlyStopping(
        monitor='val_loss', patience=config.EPOCHS // 5, verbose=1,
        mode='min', restore_best_weights=True
    )
    model_checkpoint = ModelCheckpoint(
        config.AUTOENCODER_MODEL_PATH, save_best_only=True,
        monitor='val_loss', mode='min', verbose=1
    )
    
    logger.info(f"Starting training for {config.EPOCHS} epochs...")
    autoencoder.fit(
        scaled_data, scaled_data,
        epochs=config.EPOCHS, batch_size=config.BATCH_SIZE,
        shuffle=True, validation_split=0.2,
        callbacks=[early_stopping, model_checkpoint],
        verbose=1
    )
    logger.info(f"Autoencoder training finished. Model saved to {config.AUTOENCODER_MODEL_PATH}.")

def main():
    """Main function to run the complete training pipeline."""
    logger.info("--- Starting Falcontag AI Agent Model Training Process ---")
    try:
        # Load and preprocess data
        df = load_data()
        scaled_data = preprocess_data(df)
        
        # Build and train the model
        input_dim = scaled_data.shape[1]
        autoencoder = build_autoencoder(input_dim)
        train_model(autoencoder, scaled_data)
        
        logger.info("--- Model training complete. ---")
    except Exception as e:
        logger.critical(f"An unrecoverable error occurred during training: {e}")

if __name__ == "__main__":
    main()
