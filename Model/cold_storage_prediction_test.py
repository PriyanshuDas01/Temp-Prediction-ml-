"""
Cold Storage Temperature Prediction using Machine Learning
Based on: Predicting Cold Storage Temperature Using Machine Learning Techniques
Authors: Taniya Paul, Hrittika Kar, Hrishikesh Dnyaneshwar Munde
NIT Agartala, 2026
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
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)

class ColdStorageDataGenerator:
    """Generate synthetic cold storage sensor data"""
    
    def __init__(self, n_samples=10000):
        self.n_samples = n_samples
        
    def generate_data(self):
        """Generate realistic cold storage sensor data"""
        # Time series
        timestamps = pd.date_range(start='2024-01-01', periods=self.n_samples, freq='1min')
        
        # Base temperature with daily cycle
        hours = np.arange(self.n_samples) / 60
        base_temp = -18 + 2 * np.sin(2 * np.pi * hours / 24)
        
        # Outside temperature (ambient)
        outside_temp = 25 + 10 * np.sin(2 * np.pi * hours / 24) + np.random.normal(0, 2, self.n_samples)
        
        # Humidity
        humidity = 70 + 10 * np.sin(2 * np.pi * hours / 24) + np.random.normal(0, 3, self.n_samples)
        humidity = np.clip(humidity, 50, 90)
        
        # Door status (open/closed) - more frequent during day hours
        door_prob = 0.05 + 0.1 * (np.sin(2 * np.pi * hours / 24) > 0)
        door_status = np.random.binomial(1, door_prob)
        
        # Compressor status - reactive to temperature
        compressor_status = np.zeros(self.n_samples)
        inside_temp = base_temp.copy()
        
        # Simulate temperature dynamics with compressor
        for i in range(1, self.n_samples):
            # Temperature rise when door open
            if door_status[i]:
                inside_temp[i] = inside_temp[i-1] + 0.5 + np.random.normal(0, 0.1)
            else:
                inside_temp[i] = inside_temp[i-1] + np.random.normal(0, 0.05)
            
            # Compressor turns on if temp > -17°C
            if inside_temp[i] > -17:
                compressor_status[i] = 1
            
            # Cooling effect when compressor is on
            if compressor_status[i] == 1:
                inside_temp[i] -= 0.3
            
            # Ambient temperature influence
            inside_temp[i] += (outside_temp[i] - 25) * 0.01
        
        # Create DataFrame
        data = pd.DataFrame({
            'Timestamp': timestamps,
            'Inside_Temp': inside_temp,
            'Outside_Temp': outside_temp,
            'Humidity': humidity,
            'Door_Status': door_status,
            'Compressor_Status': compressor_status
        })
        
        return data


class DataPreprocessor:
    """Handle data preprocessing steps"""
    
    def __init__(self):
        self.scaler = MinMaxScaler()
        
    def handle_missing_values(self, df):
        """Forward fill and interpolate missing values"""
        df = df.fillna(method='ffill')
        df = df.interpolate(method='linear')
        return df
    
    def remove_outliers(self, df, columns):
        """Remove outliers using IQR method"""
        for col in columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Replace outliers with median
            median_val = df[col].median()
            df.loc[(df[col] < lower_bound) | (df[col] > upper_bound), col] = median_val
        
        return df
    
    def normalize_data(self, df, columns):
        """Min-Max normalization"""
        df[columns] = self.scaler.fit_transform(df[columns])
        return df


class FeatureEngineer:
    """Create engineered features from raw sensor data"""
    
    def create_lag_features(self, df, column, lags=[1, 2, 3, 5, 10, 15]):
        """Create lag features"""
        for lag in lags:
            df[f'{column}_lag{lag}'] = df[column].shift(lag)
        return df
    
    def create_rolling_features(self, df, column, windows=[5, 10, 15]):
        """Create rolling average features"""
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
        """Extract time-based features"""
        df['Hour'] = df['Timestamp'].dt.hour
        df['DayOfWeek'] = df['Timestamp'].dt.dayofweek
        df['Month'] = df['Timestamp'].dt.month
        return df
    
    def engineer_all_features(self, df):
        """Apply all feature engineering steps"""
        df = self.create_lag_features(df, 'Inside_Temp')
        df = self.create_rolling_features(df, 'Inside_Temp')
        df = self.create_door_duration(df)
        df = self.create_compressor_runtime(df)
        df = self.create_time_features(df)
        
        # Drop rows with NaN values created by lag/rolling
        df = df.dropna()
        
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
    
    # Step 1: Generate Data
    print("\n[1/7] Generating synthetic cold storage sensor data...")
    data_generator = ColdStorageDataGenerator(n_samples=10000)
    df = data_generator.generate_data()
    print(f"Generated {len(df)} data points")
    print(f"Data shape: {df.shape}")
    
    # Step 2: Data Preprocessing
    print("\n[2/7] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df = preprocessor.handle_missing_values(df)
    df = preprocessor.remove_outliers(df, ['Inside_Temp', 'Outside_Temp', 'Humidity'])
    print("Preprocessing complete")
    
    # Step 3: Feature Engineering
    print("\n[3/7] Engineering features...")
    feature_engineer = FeatureEngineer()
    df = feature_engineer.engineer_all_features(df)
    print(f"Features created. New shape: {df.shape}")
    
    # Prepare features and target
    feature_columns = [col for col in df.columns if col not in ['Timestamp', 'Inside_Temp']]
    X = df[feature_columns].values
    y = df['Inside_Temp'].values
    
    # Normalize features
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, shuffle=False
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Store results
    results = {}
    
    # Step 4: Train Random Forest Model
    print("\n[4/7] Training Random Forest model...")
    rf_model = RandomForestModel(n_estimators=100, max_depth=20)
    rf_model.train(X_train, y_train)
    rf_predictions = rf_model.predict(X_test)
    results['Random Forest'] = evaluate_model(y_test, rf_predictions, "Random Forest")
    plot_predictions(y_test, rf_predictions, "Random Forest")
    
    # Step 5: Train LSTM Model
    print("\n[5/7] Training LSTM model...")
    lstm_model = LSTMModel(sequence_length=15, n_features=X_train.shape[1])
    lstm_model.build_model()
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
    
    print("\n" + "=" * 70)
    print("Expected Results (as per thesis):")
    print("LSTM Model: RMSE = 0.43°C, R² = 0.97")
    print("Random Forest: RMSE = 0.61°C, R² = 0.94")
    print("=" * 70)
    
    print("\n✓ All visualizations saved:")
    print("  - random_forest_predictions.png")
    print("  - lstm_predictions.png")
    print("  - model_comparison.png")
    
    print("\n✓ Project execution complete!")


if __name__ == "__main__":
    main()
