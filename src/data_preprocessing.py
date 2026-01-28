"""
Data Preprocessing Module
==========================

This module handles:
- Loading the Heart Failure dataset
- Encoding categorical variables
- Scaling numerical features
- Train-test splitting (optional, as we use K-Fold CV)
- Data validation and quality checks

Author: Nguyen Thanh Cong
Date: January 28, 2026
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    DATASET_PATH, PROCESSED_DATA_DIR, PREPROCESSING_CONFIG,
    FEATURE_NAMES, RANDOM_STATE
)


class HeartFailurePreprocessor:
    """
    Preprocessor for Heart Failure Prediction Dataset
    """
    
    def __init__(self, config=None):
        """
        Initialize preprocessor with configuration
        
        Parameters:
        -----------
        config : dict, optional
            Preprocessing configuration. If None, uses default from config.py
        """
        self.config = config or PREPROCESSING_CONFIG
        self.label_encoders = {}
        self.scaler = None
        self.feature_names = None
        self.target_name = self.config['target_column']
        
    def load_data(self, filepath=None):
        """
        Load the Heart Failure dataset
        
        Parameters:
        -----------
        filepath : str, optional
            Path to the CSV file. If None, uses default from config
            
        Returns:
        --------
        pd.DataFrame : Loaded dataset
        """
        if filepath is None:
            filepath = DATASET_PATH
            
        try:
            df = pd.read_csv(filepath)
            print(f"✓ Dataset loaded successfully from {filepath}")
            print(f"  Shape: {df.shape}")
            print(f"  Features: {df.shape[1] - 1}")
            print(f"  Samples: {df.shape[0]}")
            return df
        except Exception as e:
            raise FileNotFoundError(f"Error loading dataset: {e}")
    
    def explore_data(self, df):
        """
        Perform basic exploratory data analysis
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset to explore
            
        Returns:
        --------
        dict : Dictionary containing exploration results
        """
        exploration = {
            'shape': df.shape,
            'missing_values': df.isnull().sum().to_dict(),
            'duplicates': df.duplicated().sum(),
            'target_distribution': df[self.target_name].value_counts().to_dict(),
            'dtypes': df.dtypes.to_dict(),
        }
        
        print("\n" + "="*60)
        print("DATA EXPLORATION")
        print("="*60)
        print(f"Shape: {exploration['shape']}")
        print(f"\nMissing Values:\n{pd.Series(exploration['missing_values'])}")
        print(f"\nDuplicates: {exploration['duplicates']}")
        print(f"\nTarget Distribution:\n{pd.Series(exploration['target_distribution'])}")
        
        # Calculate class balance
        target_counts = pd.Series(exploration['target_distribution'])
        balance_ratio = target_counts.min() / target_counts.max()
        print(f"\nClass Balance Ratio: {balance_ratio:.2f}")
        
        if balance_ratio < 0.7:
            print("⚠ Warning: Dataset is imbalanced. Consider using stratified sampling.")
        
        return exploration
    
    def encode_categorical(self, df, fit=True):
        """
        Encode categorical variables using Label Encoding
        
        Parameters:
        -----------
        df : pd.DataFrame
            Dataset with categorical features
        fit : bool, default=True
            Whether to fit the encoders or use existing ones
            
        Returns:
        --------
        pd.DataFrame : Dataset with encoded categorical features
        """
        df_encoded = df.copy()
        categorical_features = self.config['categorical_features']
        
        print("\n" + "="*60)
        print("ENCODING CATEGORICAL FEATURES")
        print("="*60)
        
        for feature in categorical_features:
            if feature not in df.columns:
                print(f"⚠ Warning: Feature '{feature}' not found in dataset")
                continue
                
            if fit:
                # Fit and transform
                le = LabelEncoder()
                df_encoded[feature] = le.fit_transform(df[feature])
                self.label_encoders[feature] = le
                
                # Show encoding mapping
                unique_values = df[feature].unique()
                encoded_values = le.transform(unique_values)
                mapping = dict(zip(unique_values, encoded_values))
                print(f"✓ {feature}: {mapping}")
            else:
                # Transform using existing encoder
                if feature in self.label_encoders:
                    df_encoded[feature] = self.label_encoders[feature].transform(df[feature])
                else:
                    raise ValueError(f"No encoder found for feature '{feature}'")
        
        return df_encoded
    
    def scale_features(self, X, fit=True):
        """
        Scale numerical features
        
        Parameters:
        -----------
        X : np.ndarray or pd.DataFrame
            Features to scale
        fit : bool, default=True
            Whether to fit the scaler or use existing one
            
        Returns:
        --------
        np.ndarray : Scaled features
        """
        scaler_type = self.config.get('scaler_type', 'standard')
        
        if fit:
            print(f"\n✓ Fitting {scaler_type} scaler...")
            
            if scaler_type == 'standard':
                self.scaler = StandardScaler()
            elif scaler_type == 'minmax':
                self.scaler = MinMaxScaler()
            elif scaler_type == 'robust':
                self.scaler = RobustScaler()
            else:
                raise ValueError(f"Unknown scaler type: {scaler_type}")
            
            X_scaled = self.scaler.fit_transform(X)
        else:
            if self.scaler is None:
                raise ValueError("Scaler has not been fitted yet")
            X_scaled = self.scaler.transform(X)
        
        return X_scaled
    
    def prepare_features_target(self, df):
        """
        Separate features and target variable
        
        Parameters:
        -----------
        df : pd.DataFrame
            Preprocessed dataset
            
        Returns:
        --------
        tuple : (X, y) where X is features and y is target
        """
        X = df.drop(columns=[self.target_name])
        y = df[self.target_name]
        
        # Store feature names
        self.feature_names = X.columns.tolist()
        
        print("\n" + "="*60)
        print("FEATURES AND TARGET PREPARED")
        print("="*60)
        print(f"Features shape: {X.shape}")
        print(f"Target shape: {y.shape}")
        print(f"Feature names: {self.feature_names}")
        
        return X.values, y.values
    
    def split_data(self, X, y, test_size=None, random_state=None):
        """
        Split data into train and test sets
        
        Note: This is optional for K-Fold CV, but useful for final evaluation
        
        Parameters:
        -----------
        X : np.ndarray
            Features
        y : np.ndarray
            Target
        test_size : float, optional
            Proportion of test set
        random_state : int, optional
            Random seed
            
        Returns:
        --------
        tuple : (X_train, X_test, y_train, y_test)
        """
        if test_size is None:
            test_size = self.config.get('test_size', 0.2)
        if random_state is None:
            random_state = self.config.get('random_state', RANDOM_STATE)
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print("\n" + "="*60)
        print("TRAIN-TEST SPLIT")
        print("="*60)
        print(f"Train set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        print(f"Test size: {test_size * 100}%")
        
        return X_train, X_test, y_train, y_test
    
    def fit_transform(self, df):
        """
        Complete preprocessing pipeline: encode, scale, split
        
        Parameters:
        -----------
        df : pd.DataFrame
            Raw dataset
            
        Returns:
        --------
        dict : Dictionary containing processed data
        """
        print("\n" + "="*60)
        print("STARTING PREPROCESSING PIPELINE")
        print("="*60)
        
        # 1. Explore data
        exploration = self.explore_data(df)
        
        # 2. Encode categorical features
        df_encoded = self.encode_categorical(df, fit=True)
        
        # 3. Prepare features and target
        X, y = self.prepare_features_target(df_encoded)
        
        # 4. Scale features
        X_scaled = self.scale_features(X, fit=True)
        
        # 5. Split data (optional for K-Fold, but useful for final test)
        X_train, X_test, y_train, y_test = self.split_data(X_scaled, y)
        
        print("\n" + "="*60)
        print("PREPROCESSING COMPLETED")
        print("="*60)
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'X_full': X_scaled,
            'y_full': y,
            'feature_names': self.feature_names,
            'exploration': exploration
        }
    
    def transform(self, df):
        """
        Transform new data using fitted preprocessor
        
        Parameters:
        -----------
        df : pd.DataFrame
            New data to transform
            
        Returns:
        --------
        np.ndarray : Transformed features
        """
        # Encode
        df_encoded = self.encode_categorical(df, fit=False)
        
        # Separate features
        X = df_encoded.drop(columns=[self.target_name]).values
        
        # Scale
        X_scaled = self.scale_features(X, fit=False)
        
        return X_scaled
    
    def save_preprocessor(self, filepath=None):
        """
        Save the fitted preprocessor
        
        Parameters:
        -----------
        filepath : str, optional
            Path to save the preprocessor
        """
        if filepath is None:
            filepath = os.path.join(PROCESSED_DATA_DIR, 'preprocessor.pkl')
        
        preprocessor_data = {
            'label_encoders': self.label_encoders,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'config': self.config
        }
        
        joblib.dump(preprocessor_data, filepath)
        print(f"\n✓ Preprocessor saved to {filepath}")
    
    @staticmethod
    def load_preprocessor(filepath=None):
        """
        Load a fitted preprocessor
        
        Parameters:
        -----------
        filepath : str, optional
            Path to the saved preprocessor
            
        Returns:
        --------
        HeartFailurePreprocessor : Loaded preprocessor
        """
        if filepath is None:
            filepath = os.path.join(PROCESSED_DATA_DIR, 'preprocessor.pkl')
        
        preprocessor_data = joblib.load(filepath)
        
        preprocessor = HeartFailurePreprocessor(config=preprocessor_data['config'])
        preprocessor.label_encoders = preprocessor_data['label_encoders']
        preprocessor.scaler = preprocessor_data['scaler']
        preprocessor.feature_names = preprocessor_data['feature_names']
        
        print(f"\n✓ Preprocessor loaded from {filepath}")
        return preprocessor


def save_processed_data(data_dict, output_dir=None):
    """
    Save processed data to disk
    
    Parameters:
    -----------
    data_dict : dict
        Dictionary containing processed data
    output_dir : str, optional
        Directory to save the data
    """
    if output_dir is None:
        output_dir = PROCESSED_DATA_DIR
    
    # Create directory if not exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Save data
    joblib.dump(data_dict['X_train'], os.path.join(output_dir, 'X_train.pkl'))
    joblib.dump(data_dict['X_test'], os.path.join(output_dir, 'X_test.pkl'))
    joblib.dump(data_dict['y_train'], os.path.join(output_dir, 'y_train.pkl'))
    joblib.dump(data_dict['y_test'], os.path.join(output_dir, 'y_test.pkl'))
    joblib.dump(data_dict['X_full'], os.path.join(output_dir, 'X_full.pkl'))
    joblib.dump(data_dict['y_full'], os.path.join(output_dir, 'y_full.pkl'))
    joblib.dump(data_dict['feature_names'], os.path.join(output_dir, 'feature_names.pkl'))
    
    print(f"\n✓ Processed data saved to {output_dir}")


def load_processed_data(input_dir=None):
    """
    Load processed data from disk
    
    Parameters:
    -----------
    input_dir : str, optional
        Directory containing the processed data
        
    Returns:
    --------
    dict : Dictionary containing processed data
    """
    if input_dir is None:
        input_dir = PROCESSED_DATA_DIR
    
    data_dict = {
        'X_train': joblib.load(os.path.join(input_dir, 'X_train.pkl')),
        'X_test': joblib.load(os.path.join(input_dir, 'X_test.pkl')),
        'y_train': joblib.load(os.path.join(input_dir, 'y_train.pkl')),
        'y_test': joblib.load(os.path.join(input_dir, 'y_test.pkl')),
        'X_full': joblib.load(os.path.join(input_dir, 'X_full.pkl')),
        'y_full': joblib.load(os.path.join(input_dir, 'y_full.pkl')),
        'feature_names': joblib.load(os.path.join(input_dir, 'feature_names.pkl'))
    }
    
    print(f"\n✓ Processed data loaded from {input_dir}")
    return data_dict


# ============================================================================
# MAIN EXECUTION (for testing)
# ============================================================================
if __name__ == "__main__":
    print("="*60)
    print("TESTING DATA PREPROCESSING MODULE")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = HeartFailurePreprocessor()
    
    # Load data
    df = preprocessor.load_data()
    
    # Run preprocessing pipeline
    data_dict = preprocessor.fit_transform(df)
    
    # Save preprocessor and data
    preprocessor.save_preprocessor()
    save_processed_data(data_dict)
    
    print("\n" + "="*60)
    print("PREPROCESSING TEST COMPLETED SUCCESSFULLY")
    print("="*60)
