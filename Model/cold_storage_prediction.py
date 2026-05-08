"""
Cold Storage Temperature Prediction using Machine Learning
Based on: Predicting Cold Storage Temperature Using Machine Learning Techniques
Authors: Taniya Paul, Hrittika Kar, Hrishikesh Dnyaneshwar Munde
NIT Agartala, 2026

This is the main production implementation that loads data from CSV files.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import warnings
import os
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)


class DataLoader:
    """Load and validate cold storage sensor data from CSV files"""
    
    def __init__(self, data_path='data/cold_storage_data.csv'):
        self.data_path = data_path
        
    def load_data(self):
        """
        Load cold storage sensor data from CSV file
        
        Expected CSV format:
        Timestamp, Inside_Temp, Outside_Temp, Humidity, Door_Status, Compressor_Status
        
        Data sources can be:
        - IoT sensor data exported from cloud platforms (AWS IoT, Azure IoT Hub)
        - SCADA system exports
        - Building Management System (BMS) logs
        - Manual sensor readings compiled into CSV
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(
                f"Data file not found: {self.data_path}\n"
                f"Please ensure your cold storage sensor data CSV is placed at: {self.data_path}\n"
                f"Expected columns: Timestamp, Inside_Temp, Outside_Temp, Humidity, Door_Status, Compressor_Status"
            )
        
        print(f"Loading data from: {self.data_path}")
        
        # Load CSV with proper datetime parsing
        df = pd.read_csv(self.data_path, parse_dates=['Timestamp'])
        
        # Validate required columns
        required_columns = ['Timestamp', 'Inside_Temp', 'Outside_Temp', 
                          'Humidity', 'Door_Status', 'Compressor_Status']
        missing_columns = set(required_columns) - set(df.columns)
        
        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}\n"
                f"Your CSV must contain: {required_columns}"
            )
        
        # Validate data types and ranges
        self._validate_data(df)
        
        print(f"✓ Successfully loaded {len(df)} data points")
        print(f"✓ Date range: {df['Timestamp'].min()} to {df['Timestamp'].max()}")
        
        return df
    
    def _validate_data(self, df):
        """Validate data quality and ranges"""
        # Check for reasonable temperature ranges
        if df['Inside_Temp'].min() < -50 or df['Inside_Temp'].max() > 10:
            print("⚠ Warning: Inside temperature values outside typical cold storage range (-50°C to 10°C)")
        
        if df['Outside_Temp'].min() < -20 or df['Outside_Temp'].max() > 60:
            print("⚠ Warning: Outside temperature values outside typical range (-20°C to 60°C)")
        
        # Check for binary status fields
        if not df['Door_Status'].isin([0, 1]).all():
            print("⚠ Warning: Door_Status should be binary (0=closed, 1=open)")
        
        if not df['Compressor_Status'].isin([0, 1]).all():
            print("⚠ Warning: Compressor_Status should be binary (0=off, 1=on)")
        
        # Check for missing values
        missing_pct = (df.isnull().sum() / len(df)) * 100
        if missing_pct.any():
            print("\n⚠ Missing values detected:")
            for col, pct in missing_pct[missing_pct > 0].items():
                print(f"  - {col}: {pct:.2f}%")


class DataPreprocessor:
    """Handle data preprocessing steps"""
    
    def __init__(self):
        self.scaler = MinMaxScaler()
        
    def handle_missing_values(self, df):
        """Forward fill and interpolate missing values"""
        print("Handling missing values...")
        df = df.fillna(method='ffill')
        df = df.interpolate(method='linear')
        return df
    
    def remove_outliers(self, df, columns):
        """Remove outliers using IQR method"""
        print("Removing outliers...")
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Count outliers
            outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            if outliers > 0:
                print(f"  - {col}: {outliers} outliers detected and replaced")
            
            # Replace outliers with median
            median_val = df[col].median()
            df.loc[(df[col] < lower_bound) | (df[col] > upper_bound), col] = median_val
        
        return df
    
    def normalize_data(self, df, columns):
        """Min-Max normalization"""
        print("Normalizing features...")
        df[columns] = self.scaler.fit_transform(df[columns])
        return df


class FeatureEngineer:
    """Create engineered features from raw sensor data"""
    
    def create_lag_features(self, df, column, lags=[1, 2, 3, 5, 10, 15]):
        """Create lag features for temporal patterns"""
        for lag in lags:
            df[f'{column}_lag{lag}'] = df[column].shift(lag)
        return df
    
    def create_rolling_features(self, df, column, windows=[5, 10, 15]):
        """Create rolling average features for trend detection"""
        for window in windows:
            df[f'{column}_rolling{window}'] = df[column].rolling(window=window).mean()
        return df
    
    def create_door_duration(self, df, window=10):
        """Calculate door open duration in last N minutes"""
        df['Door_Duration_10min'] = df['Door_Status'].rolling(window=window).sum()
        return df
    
    def create_compressor_runtime(self, df):
        """Calculate consecutive compressor runtime"""
        df['Compressor_Runtime'] = (df['Compressor_Status'] == 1).astype(int).groupby(
            (df['Compressor_Status'] != df['Compressor_Status'].shift()).cumsum()
        ).cumsum()
        return df
    
    def create_time_features(self, df):
        """Extract time-based features from timestamp"""
        df['Hour'] = df['Timestamp'].dt.hour
        df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
        df['Month'] = df['Timestamp'].dt.month
        return df
    
    def engineer_all_features(self, df):
        """Apply all feature engineering steps"""
        print("Engineering features...")
        df = self.create_lag_features(df, 'Inside_Temp')
        df = self.create_rolling_features(df, 'Inside_Temp')
        df = self.create_door_duration(df)
        df = self.create_compressor_runtime(df)
        df = self.create_time_features(df)
        
        # Drop rows with NaN values created by lag/rolling
        initial_rows = len(df)
        df = df.dropna()
        dropped_rows = initial_rows - len(df)
        print(f"  - Created temporal and statistical features")
        print(f"  - Dropped {dropped_rows} rows with NaN values from feature creation")
        
        return df


class RandomForestModel:
    """Random Forest model for temperature prediction"""
    
    def __init__(self, n_estimators=100, max_depth=20, random_state=42):
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1
        )
        
    def train(self, X_train, y_train):
        """Train the Random Forest model"""
        self.model.fit(X_train, y_train)
        
    def predict(self, X_test):
        """Make predictions"""
        return self.model.predict(X_test)
    
    def get_feature_importance(self, feature_names):
        """Get feature importance"""
        importance = pd.DataFrame({
            'feature': feature_names,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        return importance


class LSTMModel:
    """LSTM model for temperature prediction"""
    
    def __init__(self, sequence_length=15, n_features=None):
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.model = None
        
    def build_model(self):
        """Build LSTM architecture"""
        self.model = Sequential([
            LSTM(64, activation='relu', return_sequences=True, 
                 input_shape=(self.sequence_length, self.n_features)),
            Dropout(0.2),
            LSTM(32, activation='relu'),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        self.model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
        
    def prepare_sequences(self, X, y):
        """Prepare sequences for LSTM"""
        X_seq, y_seq = [], []
        
        for i in range(len(X) - self.sequence_length):
            X_seq.append(X[i:i + self.sequence_length])
            y_seq.append(y[i + self.sequence_length])
        
        return np.array(X_seq), np.array(y_seq)
    
    def train(self, X_train, y_train, epochs=50, batch_size=32, validation_split=0.2):
        """Train the LSTM model"""
        X_train_seq, y_train_seq = self.prepare_sequences(X_train, y_train)
        
        history = self.model.fit(
            X_train_seq, y_train_seq,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=0
        )
        
        return history
    
    def predict(self, X_test, y_test):
        """Make predictions"""
        X_test_seq, y_test_seq = self.prepare_sequences(X_test, y_test)
        predictions = self.model.predict(X_test_seq, verbose=0)
        return predictions.flatten(), y_test_seq


def evaluate_model(y_true, y_pred, model_name):
    """Evaluate model performance"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name} Performance:")
    print(f"RMSE: {rmse:.2f}°C")
    print(f"MAE: {mae:.2f}°C")
    print(f"R² Score: {r2:.4f}")
    
    return {'RMSE': rmse, 'MAE': mae, 'R2': r2}


def plot_predictions(y_true, y_pred, model_name, n_points=100):
    """Plot actual vs predicted temperatures"""
    plt.figure(figsize=(12, 6))
    plt.plot(y_true[:n_points], label='Actual Temperature', linewidth=2, color='blue')
    plt.plot(y_pred[:n_points], label='Predicted Temperature', linewidth=2, 
             color='red', linestyle='--', alpha=0.7)
    plt.xlabel('Time Steps', fontsize=12)
    plt.ylabel('Temperature (°C)', fontsize=12)
    plt.title(f'Actual vs Predicted Cold Storage Temperature - {model_name}', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'{model_name.lower().replace(" ", "_")}_predictions.png', dpi=300)
    plt.close()


def plot_model_comparison(results):
    """Plot comparison of all models"""
    models = list(results.keys())
    metrics = ['RMSE', 'MAE', 'R2']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for idx, metric in enumerate(metrics):
        values = [results[model][metric] for model in models]
        axes[idx].bar(models, values, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        axes[idx].set_title(f'{metric} Comparison', fontsize=12)
        axes[idx].set_ylabel(metric, fontsize=10)
        axes[idx].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for i, v in enumerate(values):
            axes[idx].text(i, v, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=300)
    plt.close()


def main():
    """Main execution pipeline"""
    print("=" * 70)
    print("Cold Storage Temperature Prediction using Machine Learning")
    print("=" * 70)
    
    try:
        # Step 1: Load Data from CSV
        print("\n[1/7] Loading cold storage sensor data from CSV...")
        data_loader = DataLoader(data_path='data/cold_storage_data.csv')
        df = data_loader.load_data()
        print(f"Data shape: {df.shape}")
        print(f"\nData summary:")
        print(df.describe())
        
    except FileNotFoundError as e:
        print("\n" + "=" * 70)
        print("ERROR: Data file not found!")
        print("=" * 70)
        print(f"\n{str(e)}")
        print("\n" + "-" * 70)
        print("DATA SOURCE OPTIONS:")
        print("-" * 70)
        print("\n1. IoT Platform Exports:")
        print("   - AWS IoT Core: Export sensor data to S3, then download as CSV")
        print("   - Azure IoT Hub: Use Azure Stream Analytics to export to CSV")
        print("   - Google Cloud IoT: Export from BigQuery to CSV")
        print("\n2. SCADA/BMS Systems:")
        print("   - Export historical data from your Building Management System")
        print("   - Use SCADA data logging features to generate CSV reports")
        print("\n3. Manual Data Collection:")
        print("   - Compile sensor readings into CSV format")
        print("   - Use data loggers with CSV export capability")
        print("\n4. For Testing:")
        print("   - Run 'cold_storage_prediction_test.py' to use synthetic data")
        print("   - This generates realistic test data without requiring real sensors")
        print("\n" + "=" * 70)
        return
    
    # Step 2: Data Preprocessing
    print("\n[2/7] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df = preprocessor.handle_missing_values(df)
    df = preprocessor.remove_outliers(df, ['Inside_Temp', 'Outside_Temp', 'Humidity'])
    print("✓ Preprocessing complete")
    
    # Step 3: Feature Engineering
    print("\n[3/7] Engineering features...")
    feature_engineer = FeatureEngineer()
    df = feature_engineer.engineer_all_features(df)
    print(f"✓ Features created. New shape: {df.shape}")
    
    # Prepare features and target
    feature_columns = [col for col in df.columns if col not in ['Timestamp', 'Inside_Temp']]
    X = df[feature_columns].values
    y = df['Inside_Temp'].values
    
    # Normalize features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train-test split (80-20, preserving temporal order)
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"\nTraining set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Number of features: {X_train.shape[1]}")
    
    # Store results
    results = {}
    
    # Step 4: Train Random Forest Model
    print("\n[4/7] Training Random Forest model...")
    rf_model = RandomForestModel(n_estimators=100, max_depth=20)
    rf_model.train(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)
    results['Random Forest'] = evaluate_model(y_test, rf_predictions, "Random Forest")
    plot_predictions(y_test, rf_predictions, "Random Forest")
    
    # Feature importance
    feature_importance = rf_model.get_feature_importance(feature_columns)
    print("\nTop 10 Most Important Features:")
    print(feature_importance.head(10).to_string(index=False))
    
    # Step 5: Train LSTM Model
    print("\n[5/7] Training LSTM model...")
    lstm_model = LSTMModel(sequence_length=15, n_features=X_train.shape[1])
    lstm_model.build_model()
    print("LSTM Architecture:")
    print(f"  - Input: (15 time steps, {X_train.shape[1]} features)")
    print(f"  - LSTM Layer 1: 64 units")
    print(f"  - LSTM Layer 2: 32 units")
    print(f"  - Dense Layer: 16 units")
    print(f"  - Output: 1 unit (temperature)")
    lstm_model.train(X_train, y_train, epochs=50, batch_size=32)
    lstm_predictions, y_test_lstm = lstm_model.predict(X_test, y_test)
    results['LSTM'] = evaluate_model(y_test_lstm, lstm_predictions, "LSTM")
    plot_predictions(y_test_lstm, lstm_predictions, "LSTM")
    
    # Step 6: Additional baseline models for comparison
    print("\n[6/7] Training baseline models for comparison...")
    
    # Linear Regression
    from sklearn.linear_model import LinearRegression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_predictions = lr_model.predict(X_test)
    results['Linear Regression'] = evaluate_model(y_test, lr_predictions, "Linear Regression")
    
    # Decision Tree
    from sklearn.tree import DecisionTreeRegressor
    dt_model = DecisionTreeRegressor(max_depth=15, random_state=42)
    dt_model.fit(X_train, y_train)
    dt_predictions = dt_model.predict(X_test)
    results['Decision Tree'] = evaluate_model(y_test, dt_predictions, "Decision Tree")
    
    # Step 7: Generate comparison plots
    print("\n[7/7] Generating comparison visualizations...")
    plot_model_comparison(results)
    
    # Summary
    print("\n" + "=" * 70)
    print("FINAL RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Model':<20} {'RMSE (°C)':<12} {'MAE (°C)':<12} {'R² Score':<10}")
    print("-" * 70)
    for model, metrics in results.items():
        print(f"{model:<20} {metrics['RMSE']:<12.2f} {metrics['MAE']:<12.2f} {metrics['R2']:<10.4f}")
    
    # Determine best model
    best_model = min(results.items(), key=lambda x: x[1]['RMSE'])
    print("\n" + "=" * 70)
    print(f"Best Model: {best_model[0]}")
    print(f"  - RMSE: {best_model[1]['RMSE']:.2f}°C")
    print(f"  - MAE: {best_model[1]['MAE']:.2f}°C")
    print(f"  - R² Score: {best_model[1]['R2']:.4f}")
    print("=" * 70)
    
    print("\n✓ All visualizations saved:")
    print("  - random_forest_predictions.png")
    print("  - lstm_predictions.png")
    print("  - model_comparison.png")
    
    print("\n✓ Project execution complete!")
    print("\nNext Steps:")
    print("  1. Review the generated visualizations")
    print("  2. Analyze feature importance for insights")
    print("  3. Deploy the best model for real-time predictions")
    print("  4. Set up monitoring and alerting systems")


if __name__ == "__main__":
    main()
