"""
Model Evaluation Module
========================

This module provides comprehensive evaluation functionality:
- Calculate performance metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Cross-validation evaluation
- Compare multiple models
- Generate confusion matrices
- ROC curves
- Export results to CSV/Excel

Author: Nguyen Thanh Cong
Date: January 28, 2026
"""

import os
import sys
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)
from sklearn.model_selection import cross_validate, StratifiedKFold

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import METRICS_DIR, EVALUATION_CONFIG, RANDOM_STATE


class ModelEvaluator:
    """
    Comprehensive model evaluation
    """
    
    def __init__(self, config=None):
        """
        Initialize evaluator
        
        Parameters:
        -----------
        config : dict, optional
            Evaluation configuration
        """
        self.config = config or EVALUATION_CONFIG
        self.results = {}
    
    def evaluate_single_model(self, model, X_test, y_test, model_name='Model'):
        """
        Evaluate a single model on test set
        
        Parameters:
        -----------
        model : sklearn/xgboost estimator
            Trained model
        X_test : np.ndarray
            Test features
        y_test : np.ndarray
            Test target
        model_name : str
            Name of the model
            
        Returns:
        --------
        dict : Evaluation metrics
        """
        print(f"\nEvaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Basic metrics
        metrics = {
            'model_name': model_name,
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='binary', zero_division=0),
            'recall': recall_score(y_test, y_pred, average='binary', zero_division=0),
            'f1': f1_score(y_test, y_pred, average='binary', zero_division=0),
        }
        
        # ROC-AUC (if probability prediction is supported)
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
            metrics['roc_auc'] = roc_auc_score(y_test, y_proba)
            metrics['y_proba'] = y_proba
        except:
            metrics['roc_auc'] = None
            metrics['y_proba'] = None
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_test, y_pred)
        
        # Predictions
        metrics['y_pred'] = y_pred
        metrics['y_true'] = y_test
        
        # Store results
        self.results[model_name] = metrics
        
        return metrics
    
    def cross_validate_model(self, model, X, y, model_name='Model', cv_folds=5):
        """
        Evaluate model using cross-validation
        
        Parameters:
        -----------
        model : sklearn/xgboost estimator
            Model to evaluate
        X : np.ndarray
            Features
        y : np.ndarray
            Target
        model_name : str
            Name of the model
        cv_folds : int
            Number of CV folds
            
        Returns:
        --------
        dict : CV results
        """
        print(f"\nCross-validating {model_name} ({cv_folds} folds)...")
        
        # Define scoring metrics
        scoring = {
            'accuracy': 'accuracy',
            'precision': 'precision',
            'recall': 'recall',
            'f1': 'f1',
            'roc_auc': 'roc_auc'
        }
        
        # Cross-validation
        cv = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=RANDOM_STATE
        )
        
        cv_results = cross_validate(
            model, X, y,
            cv=cv,
            scoring=scoring,
            return_train_score=True,
            n_jobs=-1
        )
        
        # Calculate mean and std for each metric
        results = {
            'model_name': model_name,
        }
        
        for metric in scoring.keys():
            test_scores = cv_results[f'test_{metric}']
            train_scores = cv_results[f'train_{metric}']
            
            results[f'{metric}_mean'] = test_scores.mean()
            results[f'{metric}_std'] = test_scores.std()
            results[f'{metric}_train_mean'] = train_scores.mean()
            results[f'{metric}_scores'] = test_scores
        
        return results
    
    def compare_models(self, models_dict, X_test, y_test):
        """
        Compare multiple models
        
        Parameters:
        -----------
        models_dict : dict
            Dictionary of {model_name: model}
        X_test : np.ndarray
            Test features
        y_test : np.ndarray
            Test target
            
        Returns:
        --------
        pd.DataFrame : Comparison table
        """
        print("\n" + "="*60)
        print("COMPARING MODELS")
        print("="*60)
        
        comparison_results = []
        
        for model_name, model in models_dict.items():
            metrics = self.evaluate_single_model(model, X_test, y_test, model_name)
            
            comparison_results.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc'] if metrics['roc_auc'] else np.nan
            })
        
        comparison_df = pd.DataFrame(comparison_results)
        comparison_df = comparison_df.sort_values('F1-Score', ascending=False)
        
        print("\n" + comparison_df.to_string(index=False))
        print("\n" + "="*60)
        
        return comparison_df
    
    def print_classification_report(self, model_name):
        """
        Print detailed classification report
        
        Parameters:
        -----------
        model_name : str
            Name of the model to report
        """
        if model_name not in self.results:
            raise ValueError(f"Model '{model_name}' not found in results")
        
        metrics = self.results[model_name]
        y_true = metrics['y_true']
        y_pred = metrics['y_pred']
        
        print(f"\n{'='*60}")
        print(f"CLASSIFICATION REPORT - {model_name}")
        print(f"{'='*60}")
        print(classification_report(y_true, y_pred, target_names=['No Disease', 'Disease']))
        print(f"{'='*60}\n")
    
    def get_confusion_matrix(self, model_name):
        """
        Get confusion matrix for a model
        
        Parameters:
        -----------
        model_name : str
            Name of the model
            
        Returns:
        --------
        np.ndarray : Confusion matrix
        """
        if model_name not in self.results:
            raise ValueError(f"Model '{model_name}' not found in results")
        
        return self.results[model_name]['confusion_matrix']
    
    def get_roc_data(self, model_name):
        """
        Get ROC curve data for a model
        
        Parameters:
        -----------
        model_name : str
            Name of the model
            
        Returns:
        --------
        dict : ROC curve data (fpr, tpr, thresholds, auc)
        """
        if model_name not in self.results:
            raise ValueError(f"Model '{model_name}' not found in results")
        
        metrics = self.results[model_name]
        
        if metrics['y_proba'] is None:
            raise ValueError(f"Model '{model_name}' does not support probability prediction")
        
        y_true = metrics['y_true']
        y_proba = metrics['y_proba']
        
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        return {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds,
            'auc': auc
        }
    
    def export_results(self, filepath=None, format='csv'):
        """
        Export evaluation results
        
        Parameters:
        -----------
        filepath : str, optional
            Path to save results
        format : str, default='csv'
            Format: 'csv' or 'excel'
        """
        if filepath is None:
            os.makedirs(METRICS_DIR, exist_ok=True)
            ext = 'csv' if format == 'csv' else 'xlsx'
            filepath = os.path.join(METRICS_DIR, f'evaluation_results.{ext}')
        
        # Create summary dataframe
        summary_data = []
        
        for model_name, metrics in self.results.items():
            summary_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1'],
                'ROC-AUC': metrics['roc_auc'] if metrics['roc_auc'] else np.nan
            })
        
        summary_df = pd.DataFrame(summary_data)
        
        # Save
        if format == 'csv':
            summary_df.to_csv(filepath, index=False)
        elif format == 'excel':
            summary_df.to_excel(filepath, index=False)
        else:
            raise ValueError(f"Unknown format: {format}")
        
        print(f"\n✓ Results exported to {filepath}")
        
        return summary_df
    
    def save_results(self, filepath=None):
        """
        Save complete results object
        
        Parameters:
        -----------
        filepath : str, optional
            Path to save results
        """
        if filepath is None:
            os.makedirs(METRICS_DIR, exist_ok=True)
            filepath = os.path.join(METRICS_DIR, 'evaluator_results.pkl')
        
        joblib.dump(self.results, filepath)
        print(f"\n✓ Complete results saved to {filepath}")
    
    @staticmethod
    def load_results(filepath=None):
        """
        Load saved results
        
        Parameters:
        -----------
        filepath : str, optional
            Path to saved results
            
        Returns:
        --------
        dict : Loaded results
        """
        if filepath is None:
            filepath = os.path.join(METRICS_DIR, 'evaluator_results.pkl')
        
        results = joblib.load(filepath)
        print(f"\n✓ Results loaded from {filepath}")
        return results


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def evaluate_with_ga_features(models_dict, X_full, y_full, selected_indices,
                               X_test=None, y_test=None):
    """
    Evaluate models with GA-selected features
    
    Parameters:
    -----------
    models_dict : dict
        Dictionary of {model_name: model}
    X_full : np.ndarray
        Full feature set
    y_full : np.ndarray
        Target
    selected_indices : list
        Indices of GA-selected features
    X_test, y_test : np.ndarray, optional
        Test set
        
    Returns:
    --------
    dict : Results for both full and GA-selected features
    """
    print("\n" + "="*60)
    print("EVALUATING WITH GA-SELECTED FEATURES")
    print("="*60)
    print(f"Full features: {X_full.shape[1]}")
    print(f"GA-selected features: {len(selected_indices)}")
    print(f"Selected indices: {selected_indices}")
    print("="*60)
    
    # Subset with GA features
    X_ga = X_full[:, selected_indices]
    
    evaluator_full = ModelEvaluator()
    evaluator_ga = ModelEvaluator()
    
    if X_test is not None and y_test is not None:
        # Test set evaluation
        X_test_ga = X_test[:, selected_indices]
        
        print("\n>>> Evaluating with FULL features:")
        comparison_full = evaluator_full.compare_models(models_dict, X_test, y_test)
        
        print("\n>>> Evaluating with GA-SELECTED features:")
        comparison_ga = evaluator_ga.compare_models(models_dict, X_test_ga, y_test)
        
    else:
        # Cross-validation evaluation
        print("\n>>> Cross-validating with FULL features:")
        cv_results_full = {}
        for model_name, model in models_dict.items():
            cv_results_full[model_name] = evaluator_full.cross_validate_model(
                model, X_full, y_full, model_name
            )
        
        print("\n>>> Cross-validating with GA-SELECTED features:")
        cv_results_ga = {}
        for model_name, model in models_dict.items():
            cv_results_ga[model_name] = evaluator_ga.cross_validate_model(
                model, X_ga, y_full, model_name
            )
        
        comparison_full = None
        comparison_ga = None
    
    return {
        'evaluator_full': evaluator_full,
        'evaluator_ga': evaluator_ga,
        'comparison_full': comparison_full,
        'comparison_ga': comparison_ga
    }


def create_comparison_table(results_full, results_ga, model_names):
    """
    Create side-by-side comparison table
    
    Parameters:
    -----------
    results_full : dict
        Results with full features
    results_ga : dict
        Results with GA features
    model_names : list
        List of model names
        
    Returns:
    --------
    pd.DataFrame : Comparison table
    """
    comparison_data = []
    
    for model_name in model_names:
        row = {'Model': model_name}
        
        # Full features metrics
        if model_name in results_full:
            metrics_full = results_full[model_name]
            row['Accuracy (Full)'] = metrics_full['accuracy']
            row['F1 (Full)'] = metrics_full['f1']
            row['ROC-AUC (Full)'] = metrics_full.get('roc_auc', np.nan)
        
        # GA features metrics
        if model_name in results_ga:
            metrics_ga = results_ga[model_name]
            row['Accuracy (GA)'] = metrics_ga['accuracy']
            row['F1 (GA)'] = metrics_ga['f1']
            row['ROC-AUC (GA)'] = metrics_ga.get('roc_auc', np.nan)
        
        # Calculate improvements
        if 'Accuracy (Full)' in row and 'Accuracy (GA)' in row:
            row['Accuracy Δ'] = row['Accuracy (GA)'] - row['Accuracy (Full)']
            row['F1 Δ'] = row['F1 (GA)'] - row['F1 (Full)']
        
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    return comparison_df


# ============================================================================
# MAIN EXECUTION (for testing)
# ============================================================================
if __name__ == "__main__":
    print("="*60)
    print("TESTING EVALUATION MODULE")
    print("="*60)
    
    # Load data
    from data_preprocessing import load_processed_data
    from models import train_naive_bayes, train_random_forest
    
    data = load_processed_data()
    X_train = data['X_train']
    y_train = data['y_train']
    X_test = data['X_test']
    y_test = data['y_test']
    
    # Train two models for testing
    print("\nTraining models for testing...")
    nb_results = train_naive_bayes(X_train, y_train, save=False)
    rf_results = train_random_forest(X_train, y_train, tune_hyperparameters=False, save=False)
    
    # Evaluate
    evaluator = ModelEvaluator()
    
    models_dict = {
        'Naive Bayes': nb_results['model'],
        'Random Forest': rf_results['model']
    }
    
    comparison = evaluator.compare_models(models_dict, X_test, y_test)
    
    # Export
    evaluator.export_results()
    
    print("\n" + "="*60)
    print("EVALUATION TEST COMPLETED SUCCESSFULLY")
    print("="*60)
