"""
Machine Learning Models Module
===============================

This module implements various ML models for Heart Failure prediction:
- Naive Bayes (Baseline)
- Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP) Neural Network
- Random Forest
- XGBoost

Each model supports:
- K-Fold Cross-Validation
- Hyperparameter tuning with GridSearchCV
- Training and prediction
- Model persistence

Author: Nguyen Thanh Cong
Date: January 28, 2026
"""

import os
import sys
import numpy as np
import joblib
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODELS_CONFIG, MODELS_DIR, RANDOM_STATE, PREPROCESSING_CONFIG


class ModelTrainer:
    """
    Unified trainer for all ML models
    """
    
    def __init__(self, model_type, config=None, random_state=None):
        """
        Initialize model trainer
        
        Parameters:
        -----------
        model_type : str
            Type of model: 'naive_bayes', 'svm', 'mlp', 'random_forest', 'xgboost'
        config : dict, optional
            Model configuration
        random_state : int, optional
            Random seed
        """
        self.model_type = model_type
        self.config = config or MODELS_CONFIG.get(model_type, {})
        self.random_state = random_state or RANDOM_STATE
        self.model = None
        self.best_params = None
        self.cv_scores = None
        
    def _create_model(self, **params):
        """
        Create model instance based on type
        
        Parameters:
        -----------
        **params : dict
            Model parameters
            
        Returns:
        --------
        model : sklearn/xgboost estimator
        """
        if self.model_type == 'naive_bayes':
            return GaussianNB(**params)
        
        elif self.model_type == 'svm':
            default_params = self.config.get('params', {})
            default_params.update(params)
            return SVC(**default_params)
        
        elif self.model_type == 'mlp':
            default_params = self.config.get('params', {})
            default_params.update(params)
            return MLPClassifier(**default_params)
        
        elif self.model_type == 'random_forest':
            default_params = self.config.get('params', {})
            default_params.update(params)
            return RandomForestClassifier(**default_params)
        
        elif self.model_type == 'xgboost':
            default_params = self.config.get('params', {})
            default_params.update(params)
            return XGBClassifier(**default_params)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
    
    def train(self, X_train, y_train, tune_hyperparameters=True, cv_folds=5):
        """
        Train the model with optional hyperparameter tuning
        
        Parameters:
        -----------
        X_train : np.ndarray
            Training features
        y_train : np.ndarray
            Training target
        tune_hyperparameters : bool, default=True
            Whether to perform GridSearchCV
        cv_folds : int, default=5
            Number of cross-validation folds
            
        Returns:
        --------
        self : ModelTrainer
            Fitted trainer
        """
        print(f"\n{'='*60}")
        print(f"TRAINING {self.model_type.upper()}")
        print(f"{'='*60}")
        
        if tune_hyperparameters and 'grid_search' in self.config:
            # Grid Search with Cross-Validation
            print("Performing hyperparameter tuning with GridSearchCV...")
            
            base_model = self._create_model()
            param_grid = self.config['grid_search']
            
            # Use StratifiedKFold for better class distribution
            cv = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=self.random_state
            )
            
            grid_search = GridSearchCV(
                estimator=base_model,
                param_grid=param_grid,
                cv=cv,
                scoring='f1',
                n_jobs=-1,
                verbose=1
            )
            
            grid_search.fit(X_train, y_train)
            
            self.model = grid_search.best_estimator_
            self.best_params = grid_search.best_params_
            self.cv_scores = grid_search.best_score_
            
            print(f"\n✓ Best parameters: {self.best_params}")
            print(f"✓ Best CV F1-Score: {self.cv_scores:.4f}")
            
        else:
            # Train with default parameters
            print("Training with default parameters...")
            
            self.model = self._create_model()
            self.model.fit(X_train, y_train)
            
            # Evaluate with cross-validation
            cv = StratifiedKFold(
                n_splits=cv_folds,
                shuffle=True,
                random_state=self.random_state
            )
            
            scores = cross_val_score(
                self.model, X_train, y_train,
                cv=cv, scoring='f1', n_jobs=-1
            )
            
            self.cv_scores = scores.mean()
            print(f"✓ CV F1-Score: {self.cv_scores:.4f} (+/- {scores.std():.4f})")
        
        print(f"{'='*60}\n")
        return self
    
    def predict(self, X):
        """
        Make predictions
        
        Parameters:
        -----------
        X : np.ndarray
            Features
            
        Returns:
        --------
        np.ndarray : Predictions
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Predict class probabilities
        
        Parameters:
        -----------
        X : np.ndarray
            Features
            
        Returns:
        --------
        np.ndarray : Class probabilities
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")
        
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise AttributeError(f"{self.model_type} does not support predict_proba")
    
    def evaluate(self, X_test, y_test):
        """
        Evaluate model on test set
        
        Parameters:
        -----------
        X_test : np.ndarray
            Test features
        y_test : np.ndarray
            Test target
            
        Returns:
        --------
        dict : Evaluation metrics
        """
        y_pred = self.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary'),
            'recall': recall_score(y_test, y_pred, average='binary'),
            'f1': f1_score(y_test, y_pred, average='binary'),
        }
        
        # Add ROC-AUC if model supports probability prediction
        try:
            y_proba = self.predict_proba(X_test)[:, 1]
            metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
        except:
            metrics['roc_auc'] = None
        
        return metrics
    
    def save_model(self, filepath=None):
        """
        Save trained model
        
        Parameters:
        -----------
        filepath : str, optional
            Path to save model
        """
        if filepath is None:
            os.makedirs(MODELS_DIR, exist_ok=True)
            filepath = os.path.join(MODELS_DIR, f'{self.model_type}.pkl')
        
        model_data = {
            'model': self.model,
            'model_type': self.model_type,
            'best_params': self.best_params,
            'cv_scores': self.cv_scores,
            'config': self.config
        }
        
        joblib.dump(model_data, filepath)
        print(f"✓ Model saved to {filepath}")
    
    @staticmethod
    def load_model(filepath):
        """
        Load saved model
        
        Parameters:
        -----------
        filepath : str
            Path to saved model
            
        Returns:
        --------
        ModelTrainer : Loaded trainer
        """
        model_data = joblib.load(filepath)
        
        trainer = ModelTrainer(
            model_type=model_data['model_type'],
            config=model_data['config']
        )
        trainer.model = model_data['model']
        trainer.best_params = model_data['best_params']
        trainer.cv_scores = model_data['cv_scores']
        
        print(f"✓ Model loaded from {filepath}")
        return trainer


# ============================================================================
# CONVENIENCE FUNCTIONS FOR EACH MODEL
# ============================================================================

def train_naive_bayes(X_train, y_train, X_test=None, y_test=None, save=True):
    """
    Train Naive Bayes (Baseline)
    
    Parameters:
    -----------
    X_train, y_train : np.ndarray
        Training data
    X_test, y_test : np.ndarray, optional
        Test data for evaluation
    save : bool, default=True
        Whether to save model
        
    Returns:
    --------
    dict : Results including model and metrics
    """
    trainer = ModelTrainer('naive_bayes')
    trainer.train(X_train, y_train, tune_hyperparameters=False)
    
    results = {
        'trainer': trainer,
        'model': trainer.model,
        'cv_score': trainer.cv_scores
    }
    
    if X_test is not None and y_test is not None:
        metrics = trainer.evaluate(X_test, y_test)
        results['test_metrics'] = metrics
    
    if save:
        trainer.save_model()
    
    return results


def train_svm(X_train, y_train, X_test=None, y_test=None, 
              tune_hyperparameters=True, save=True):
    """
    Train Support Vector Machine
    
    Parameters:
    -----------
    X_train, y_train : np.ndarray
        Training data
    X_test, y_test : np.ndarray, optional
        Test data for evaluation
    tune_hyperparameters : bool, default=True
        Whether to perform GridSearch
    save : bool, default=True
        Whether to save model
        
    Returns:
    --------
    dict : Results including model and metrics
    """
    trainer = ModelTrainer('svm')
    trainer.train(X_train, y_train, tune_hyperparameters=tune_hyperparameters)
    
    results = {
        'trainer': trainer,
        'model': trainer.model,
        'best_params': trainer.best_params,
        'cv_score': trainer.cv_scores
    }
    
    if X_test is not None and y_test is not None:
        metrics = trainer.evaluate(X_test, y_test)
        results['test_metrics'] = metrics
    
    if save:
        trainer.save_model()
    
    return results


def train_mlp(X_train, y_train, X_test=None, y_test=None,
              tune_hyperparameters=True, save=True):
    """
    Train Multi-Layer Perceptron Neural Network
    
    Parameters:
    -----------
    X_train, y_train : np.ndarray
        Training data
    X_test, y_test : np.ndarray, optional
        Test data for evaluation
    tune_hyperparameters : bool, default=True
        Whether to perform GridSearch
    save : bool, default=True
        Whether to save model
        
    Returns:
    --------
    dict : Results including model and metrics
    """
    trainer = ModelTrainer('mlp')
    trainer.train(X_train, y_train, tune_hyperparameters=tune_hyperparameters)
    
    results = {
        'trainer': trainer,
        'model': trainer.model,
        'best_params': trainer.best_params,
        'cv_score': trainer.cv_scores
    }
    
    if X_test is not None and y_test is not None:
        metrics = trainer.evaluate(X_test, y_test)
        results['test_metrics'] = metrics
    
    if save:
        trainer.save_model()
    
    return results


def train_random_forest(X_train, y_train, X_test=None, y_test=None,
                        tune_hyperparameters=True, save=True):
    """
    Train Random Forest
    
    Parameters:
    -----------
    X_train, y_train : np.ndarray
        Training data
    X_test, y_test : np.ndarray, optional
        Test data for evaluation
    tune_hyperparameters : bool, default=True
        Whether to perform GridSearch
    save : bool, default=True
        Whether to save model
        
    Returns:
    --------
    dict : Results including model and metrics
    """
    trainer = ModelTrainer('random_forest')
    trainer.train(X_train, y_train, tune_hyperparameters=tune_hyperparameters)
    
    results = {
        'trainer': trainer,
        'model': trainer.model,
        'best_params': trainer.best_params,
        'cv_score': trainer.cv_scores
    }
    
    if X_test is not None and y_test is not None:
        metrics = trainer.evaluate(X_test, y_test)
        results['test_metrics'] = metrics
    
    if save:
        trainer.save_model()
    
    return results


def train_xgboost(X_train, y_train, X_test=None, y_test=None,
                  tune_hyperparameters=True, save=True):
    """
    Train XGBoost
    
    Parameters:
    -----------
    X_train, y_train : np.ndarray
        Training data
    X_test, y_test : np.ndarray, optional
        Test data for evaluation
    tune_hyperparameters : bool, default=True
        Whether to perform GridSearch
    save : bool, default=True
        Whether to save model
        
    Returns:
    --------
    dict : Results including model and metrics
    """
    trainer = ModelTrainer('xgboost')
    trainer.train(X_train, y_train, tune_hyperparameters=tune_hyperparameters)
    
    results = {
        'trainer': trainer,
        'model': trainer.model,
        'best_params': trainer.best_params,
        'cv_score': trainer.cv_scores
    }
    
    if X_test is not None and y_test is not None:
        metrics = trainer.evaluate(X_test, y_test)
        results['test_metrics'] = metrics
    
    if save:
        trainer.save_model()
    
    return results


# ============================================================================
# BATCH TRAINING
# ============================================================================

def train_all_models(X_train, y_train, X_test=None, y_test=None,
                     tune_hyperparameters=True, save=True):
    """
    Train all models
    
    Parameters:
    -----------
    X_train, y_train : np.ndarray
        Training data
    X_test, y_test : np.ndarray, optional
        Test data for evaluation
    tune_hyperparameters : bool, default=True
        Whether to perform GridSearch
    save : bool, default=True
        Whether to save models
        
    Returns:
    --------
    dict : Results for all models
    """
    print("\n" + "="*60)
    print("TRAINING ALL MODELS")
    print("="*60)
    
    results = {}
    
    # Naive Bayes (Baseline)
    print("\n[1/5] Training Naive Bayes (Baseline)...")
    results['naive_bayes'] = train_naive_bayes(
        X_train, y_train, X_test, y_test, save=save
    )
    
    # SVM
    print("\n[2/5] Training SVM...")
    results['svm'] = train_svm(
        X_train, y_train, X_test, y_test,
        tune_hyperparameters=tune_hyperparameters, save=save
    )
    
    # MLP
    print("\n[3/5] Training MLP Neural Network...")
    results['mlp'] = train_mlp(
        X_train, y_train, X_test, y_test,
        tune_hyperparameters=tune_hyperparameters, save=save
    )
    
    # Random Forest
    print("\n[4/5] Training Random Forest...")
    results['random_forest'] = train_random_forest(
        X_train, y_train, X_test, y_test,
        tune_hyperparameters=tune_hyperparameters, save=save
    )
    
    # XGBoost
    print("\n[5/5] Training XGBoost...")
    results['xgboost'] = train_xgboost(
        X_train, y_train, X_test, y_test,
        tune_hyperparameters=tune_hyperparameters, save=save
    )
    
    print("\n" + "="*60)
    print("ALL MODELS TRAINED SUCCESSFULLY")
    print("="*60)
    
    return results


# ============================================================================
# MAIN EXECUTION (for testing)
# ============================================================================
if __name__ == "__main__":
    print("="*60)
    print("TESTING MODELS MODULE")
    print("="*60)
    
    # Load preprocessed data
    from data_preprocessing import load_processed_data
    
    data = load_processed_data()
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    # Test training a single model (Naive Bayes for speed)
    print("\nTesting Naive Bayes training...")
    nb_results = train_naive_bayes(X_train, y_train, X_test, y_test)
    
    print(f"\nTest Metrics: {nb_results['test_metrics']}")
    
    print("\n" + "="*60)
    print("MODELS TEST COMPLETED SUCCESSFULLY")
    print("="*60)
