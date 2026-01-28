"""
Configuration file for Heart Failure Prediction with Genetic Algorithm
Author: Nguyen Thanh Cong
Date: January 28, 2026
"""

import os

# ============================================================================
# PATHS CONFIGURATION
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
FIGURES_DIR = os.path.join(RESULTS_DIR, 'figures')
MODELS_DIR = os.path.join(RESULTS_DIR, 'models')
METRICS_DIR = os.path.join(RESULTS_DIR, 'metrics')

# Dataset path
DATASET_PATH = os.path.join(RAW_DATA_DIR, 'heart.csv')

# ============================================================================
# DATA PREPROCESSING CONFIGURATION
# ============================================================================
PREPROCESSING_CONFIG = {
    'test_size': 0.2,  # Not used with K-Fold, but kept for reference
    'random_state': 42,
    'cv_folds': 5,  # K-Fold Cross-Validation
    
    # Features to encode
    'categorical_features': [
        'Sex', 'ChestPainType', 'RestingECG', 
        'ExerciseAngina', 'ST_Slope'
    ],
    
    # Scaling method
    'scaler_type': 'standard',  # Options: 'standard', 'minmax', 'robust'
    
    # Target variable
    'target_column': 'HeartDisease',
}

# ============================================================================
# GENETIC ALGORITHM CONFIGURATION
# ============================================================================
GA_CONFIG = {
    # Population settings
    'population_size': 50,
    'n_generations': 30,
    
    # Genetic operators probabilities
    'crossover_prob': 0.8,
    'mutation_prob': 0.02,
    
    # Selection
    'tournament_size': 3,
    'elitism_ratio': 0.1,  # Keep top 10% best individuals
    
    # Fitness function
    'fitness_metric': 'f1',  # Options: 'f1', 'accuracy', 'roc_auc'
    'fitness_model': 'random_forest',  # Model used for fitness evaluation
    'cv_folds': 5,  # Cross-validation for fitness
    
    # Convergence
    'early_stopping_generations': 10,  # Stop if no improvement for N generations
    'min_features': 3,  # Minimum number of features to select
    'max_features': 11,  # Maximum number of features (all features)
    
    # Random seed
    'random_state': 42,
    
    # Verbose
    'verbose': True,
}

# ============================================================================
# MODELS CONFIGURATION
# ============================================================================
MODELS_CONFIG = {
    # Baseline Model
    'naive_bayes': {
        'params': {},
        'description': 'Gaussian Naive Bayes - Baseline Model'
    },
    
    # Support Vector Machine
    'svm': {
        'params': {
            'kernel': 'rbf',
            'random_state': 42,
            'probability': True  # For ROC-AUC calculation
        },
        'grid_search': {
            'C': [0.1, 1, 10, 100],
            'gamma': ['scale', 'auto', 0.001, 0.01, 0.1]
        },
        'description': 'Support Vector Machine with RBF kernel'
    },
    
    # Multi-Layer Perceptron (Neural Network)
    'mlp': {
        'params': {
            'activation': 'relu',
            'solver': 'adam',
            'random_state': 42,
            'max_iter': 1000,
            'early_stopping': True,
            'validation_fraction': 0.1
        },
        'grid_search': {
            'hidden_layer_sizes': [(64, 32), (128, 64), (128, 64, 32)],
            'alpha': [0.0001, 0.001, 0.01],  # L2 regularization
            'learning_rate_init': [0.001, 0.01]
        },
        'description': 'Multi-Layer Perceptron Neural Network'
    },
    
    # Random Forest
    'random_forest': {
        'params': {
            'random_state': 42,
            'n_jobs': -1
        },
        'grid_search': {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'description': 'Random Forest Ensemble'
    },
    
    # XGBoost
    'xgboost': {
        'params': {
            'random_state': 42,
            'use_label_encoder': False,
            'eval_metric': 'logloss',
            'n_jobs': -1
        },
        'grid_search': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 5, 7, 9],
            'learning_rate': [0.01, 0.05, 0.1, 0.2],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
        },
        'description': 'XGBoost Gradient Boosting'
    }
}

# ============================================================================
# EVALUATION CONFIGURATION
# ============================================================================
EVALUATION_CONFIG = {
    'cv_folds': 5,
    'metrics': ['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
    'scoring': 'f1',  # Primary metric for model selection
    'save_models': True,
    'save_predictions': True,
    'plot_roc': True,
    'plot_confusion_matrix': True,
}

# ============================================================================
# VISUALIZATION CONFIGURATION
# ============================================================================
VISUALIZATION_CONFIG = {
    'figure_size': (10, 6),
    'dpi': 300,
    'style': 'seaborn-v0_8-darkgrid',
    'save_format': 'png',
    'color_palette': 'Set2',
    
    # Specific plot settings
    'roc_curve': {
        'figsize': (8, 6),
        'linewidth': 2
    },
    
    'confusion_matrix': {
        'figsize': (8, 6),
        'cmap': 'Blues',
        'annot': True
    },
    
    'ga_convergence': {
        'figsize': (10, 6),
        'linewidth': 2,
        'marker': 'o'
    },
    
    'feature_importance': {
        'figsize': (10, 8),
        'orientation': 'horizontal'
    }
}

# ============================================================================
# EXPERIMENT TRACKING
# ============================================================================
EXPERIMENT_CONFIG = {
    'experiment_name': 'heart_failure_ga_prediction',
    'description': 'Heart Failure Prediction with Genetic Algorithm Feature Selection',
    'author': 'Nguyen Thanh Cong',
    'date': '2026-01-28',
    
    # What to compare
    'compare_scenarios': {
        'baseline': 'All features without GA',
        'ga_optimized': 'GA-selected features',
    },
    
    # Logging
    'log_level': 'INFO',
    'save_logs': True,
}

# ============================================================================
# CONSTANTS
# ============================================================================
# Feature names (excluding target)
FEATURE_NAMES = [
    'Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol',
    'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina',
    'Oldpeak', 'ST_Slope'
]

# Number of features
N_FEATURES = len(FEATURE_NAMES)

# Random state for reproducibility
RANDOM_STATE = 42
