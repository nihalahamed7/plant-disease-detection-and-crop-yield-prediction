"""
MODULE 2: CROP YIELD PREDICTION
================================
Predicts crop yield using machine learning based on soil and climate data.

Models Supported:
- Linear Regression (baseline)
- Random Forest (ensemble)
- XGBoost (primary - recommended)
- LSTM (optional for time-series weather data)

Features:
- Multi-model training and comparison
- Automatic feature scaling
- Risk level assessment
- Cross-validation and evaluation

Author: Smart AgroAI Team
Last Modified: January 2026
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import pickle
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CropYieldPredictor:
    """
    Machine Learning model for crop yield prediction.
    
    Predicts yield (kg/hectare) based on:
    - Crop type
    - Soil properties (N, P, K, pH)
    - Climate factors (rainfall, temperature, humidity)
    - Historical yield
    """
    
    def __init__(self, model_type="xgboost", random_state=42):
        """
        Initialize the Crop Yield Predictor.
        
        Args:
            model_type (str): Type of model. Options: 'linear', 'random_forest', 'xgboost'
            random_state (int): Random seed for reproducibility
        """
        self.model_type = model_type
        self.random_state = random_state
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.target_name = None
        
        self._build_model()
        logger.info(f"CropYieldPredictor initialized with {model_type} model")
    
    def _build_model(self):
        """
        Build the selected machine learning model.
        """
        if self.model_type == "linear":
            self.model = LinearRegression()
        elif self.model_type == "random_forest":
            self.model = RandomForestRegressor(
                n_estimators=100,
                max_depth=20,
                min_samples_split=5,
                random_state=self.random_state,
                n_jobs=-1
            )
        elif self.model_type == "xgboost":
            self.model = xgb.XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=6,
                min_child_weight=1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbosity=1
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        logger.info(f"{self.model_type.upper()} model built")
    
    def prepare_data(self, data_path, test_size=0.2, scaler_type="standardscaler"):
        """
        Load and prepare data for training.
        
        Args:
            data_path (str): Path to CSV file with training data
            test_size (float): Fraction of data for testing
            scaler_type (str): Type of scaler. Options: 'standardscaler', 'minmaxscaler'
        
        Returns:
            X_train, X_test, y_train, y_test: Prepared datasets
        """
        
        # Load data
        df = pd.read_csv(data_path)
        logger.info(f"Data loaded: {df.shape[0]} samples, {df.shape[1]} features")
        
        # Separate features and target
        # Assuming target column is named 'yield_kg_per_hectare'
        target_col = 'yield_kg_per_hectare'
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in data")
        
        # Handle categorical features (e.g., crop_type)
        df_encoded = pd.get_dummies(df, columns=['crop_type'], drop_first=True)
        
        X = df_encoded.drop(target_col, axis=1)
        y = df_encoded[target_col]
        
        self.feature_names = X.columns.tolist()
        self.target_name = target_col
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=self.random_state
        )
        
        # Feature scaling
        if scaler_type == "standardscaler":
            self.scaler = StandardScaler()
        elif scaler_type == "minmaxscaler":
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaler type: {scaler_type}")
        
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)
        
        logger.info(f"Data split: {X_train.shape[0]} train, {X_test.shape[0]} test")
        logger.info(f"Features scaled using {scaler_type}")
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train, cv=5):
        """
        Train the model with cross-validation.
        
        Args:
            X_train (np.ndarray): Training features
            y_train (np.ndarray): Training target
            cv (int): Number of cross-validation folds
        """
        
        logger.info(f"Training {self.model_type} model...")
        self.model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(
            self.model, X_train, y_train,
            cv=KFold(n_splits=cv, shuffle=True, random_state=self.random_state),
            scoring='r2'
        )
        
        logger.info(f"Cross-validation R² scores: {cv_scores}")
        logger.info(f"Mean CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test target
        
        Returns:
            dict: Evaluation metrics (RMSE, MAE, R²)
        """
        
        # Predictions
        y_pred = self.model.predict(X_test)
        
        # Metrics
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Classification metrics based on Risk Level (Low > 5500, Medium > 4500, High <= 4500)
        def get_risk_class(y):
            return np.where(y > 5500, "low", np.where(y > 4500, "medium", "high"))
            
        y_test_class = get_risk_class(y_test)
        y_pred_class = get_risk_class(y_pred)
        
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
        accuracy = accuracy_score(y_test_class, y_pred_class)
        precision = precision_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        recall = recall_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        f1 = f1_score(y_test_class, y_pred_class, average='weighted', zero_division=0)
        
        metrics = {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "predictions": y_pred,
            "actuals": y_test
        }
        
        logger.info(f"\nEvaluation Metrics:")
        logger.info(f"  RMSE: {rmse:.2f} kg/hectare")
        logger.info(f"  MAE:  {mae:.2f} kg/hectare")
        logger.info(f"  R²:   {r2:.4f}")
        logger.info(f"  Accuracy:  {accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall:    {recall:.4f}")
        logger.info(f"  F1 Score:  {f1:.4f}")
        
        return metrics
    
    def predict(self, features_dict):
        """
        Predict yield for new input.
        
        Args:
            features_dict (dict): Dictionary with feature values
                Example: {
                    'crop_type': 'rice',
                    'soil_nitrogen': 50,
                    'soil_phosphorus': 30,
                    'soil_potassium': 40,
                    'soil_ph': 6.5,
                    'rainfall': 1200,
                    'temperature': 28,
                    'humidity': 70,
                    'historical_yield': 5000
                }
        
        Returns:
            dict: {
                'predicted_yield': float (kg/hectare),
                'risk_level': str ('low', 'medium', 'high'),
                'confidence': float
            }
        """
        
        # Convert to DataFrame for preprocessing
        df_input = pd.DataFrame([features_dict])
        
        # One-hot encode crop_type
        df_encoded = pd.get_dummies(df_input, columns=['crop_type'], drop_first=True)
        
        # Ensure all features are present
        for feature in self.feature_names:
            if feature not in df_encoded.columns:
                df_encoded[feature] = 0
        
        # Select only required features
        X_input = df_encoded[self.feature_names]
        
        # Scale
        X_scaled = self.scaler.transform(X_input)
        
        # Predict
        predicted_yield = self.model.predict(X_scaled)[0]
        
        # Assess risk (simple heuristic)
        if predicted_yield > 5500:
            risk_level = "low"
            confidence = 0.95
        elif predicted_yield > 4500:
            risk_level = "medium"
            confidence = 0.80
        else:
            risk_level = "high"
            confidence = 0.70
        
        result = {
            "predicted_yield": float(predicted_yield),
            "risk_level": risk_level,
            "confidence": confidence
        }
        
        logger.info(f"Prediction: {predicted_yield:.0f} kg/hectare (Risk: {risk_level})")
        return result
    
    def save_model(self, save_path):
        """
        Save trained model and scaler to disk.
        
        Args:
            save_path (str): Path to save model
        """
        model_data = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_names": self.feature_names,
            "target_name": self.target_name,
            "model_type": self.model_type
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {save_path}")
    
    def load_model(self, load_path):
        """
        Load pre-trained model and scaler from disk.
        
        Args:
            load_path (str): Path to load model
        """
        with open(load_path, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data["model"]
        self.scaler = model_data["scaler"]
        self.feature_names = model_data["feature_names"]
        self.target_name = model_data["target_name"]
        
        logger.info(f"Model loaded from {load_path}")
    
    def feature_importance(self, top_k=10):
        """
        Get feature importance (for tree-based models).
        
        Args:
            top_k (int): Number of top features to return
        
        Returns:
            dict: Feature importance scores
        """
        
        if not hasattr(self.model, 'feature_importances_'):
            logger.warning(f"{self.model_type} model doesn't support feature importance")
            return {}
        
        importances = self.model.feature_importances_
        feature_importance_dict = {
            name: float(importance)
            for name, importance in zip(self.feature_names, importances)
        }
        
        # Sort by importance
        sorted_features = sorted(
            feature_importance_dict.items(),
            key=lambda x: x[1],
            reverse=True
        )[:top_k]
        
        logger.info(f"\nTop {top_k} Important Features:")
        for feature, importance in sorted_features:
            logger.info(f"  {feature}: {importance:.4f}")
        
        return dict(sorted_features)


# ============================================================================
# EXAMPLE USAGE
# ============================================================================
def example_yield_prediction():
    """
    Example: Train and evaluate crop yield prediction model
    """
    print("\n" + "="*80)
    print("CROP YIELD PREDICTION - EXAMPLE USAGE")
    print("="*80)
    
    # Initialize predictor
    predictor = CropYieldPredictor(model_type="xgboost")
    
    print("\nModel initialized successfully!")
    print("\nNext steps:")
    print("1. Prepare CSV file with columns:")
    print("   - crop_type, soil_nitrogen, soil_phosphorus, soil_potassium")
    print("   - soil_ph, rainfall, temperature, humidity, historical_yield")
    print("   - yield_kg_per_hectare (target)")
    print("2. Call prepare_data() to load and scale data")
    print("3. Call train() to train the model")
    print("4. Call evaluate() to assess performance")
    print("5. Use predict() for new yield predictions")
    
    # Example prediction
    print("\nExample Prediction:")
    example_input = {
        'crop_type': 'rice',
        'soil_nitrogen': 50,
        'soil_phosphorus': 30,
        'soil_potassium': 40,
        'soil_ph': 6.5,
        'rainfall': 1200,
        'temperature': 28,
        'humidity': 70,
        'historical_yield': 5000
    }
    
    # Note: This will show an error until model is trained
    # This is just for demonstration
    print(f"Input: {example_input}")


if __name__ == "__main__":
    example_yield_prediction()
