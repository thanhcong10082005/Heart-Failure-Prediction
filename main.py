"""
Main Pipeline for Heart Failure Prediction with Genetic Algorithm
===================================================================

This is the main script that orchestrates the entire ML pipeline:
1. Data Loading & Preprocessing
2. Genetic Algorithm Feature Selection
3. Model Training (with full and GA-selected features)
4. Model Evaluation & Comparison
5. Visualization
6. Results Export

Usage:
    python main.py

Author: Nguyen Thanh Cong
Date: January 28, 2026
"""

import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from config import *
from src.data_preprocessing import (
    HeartFailurePreprocessor, 
    save_processed_data, 
    load_processed_data
)
from src.genetic_algorithm import GeneticFeatureSelector, run_ga_feature_selection
from src.models import (
    train_naive_bayes, train_svm, train_mlp, 
    train_random_forest, train_xgboost
)
from src.evaluation import ModelEvaluator, create_comparison_table
from src.visualization import create_all_visualizations


def print_header(text):
    """Print formatted header"""
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70 + "\n")


def print_section(text):
    """Print formatted section"""
    print("\n" + "-"*70)
    print(f">>> {text}")
    print("-"*70)


def main():
    """
    Main pipeline execution
    """
    start_time = time.time()
    
    print_header("HEART FAILURE PREDICTION WITH GENETIC ALGORITHM")
    print(f"Experiment: {EXPERIMENT_CONFIG['experiment_name']}")
    print(f"Author: {EXPERIMENT_CONFIG['author']}")
    print(f"Date: {EXPERIMENT_CONFIG['date']}")
    print(f"Description: {EXPERIMENT_CONFIG['description']}")
    
    # ========================================================================
    # STEP 1: DATA PREPROCESSING
    # ========================================================================
    print_section("STEP 1: DATA PREPROCESSING")
    
    # Check if preprocessed data exists
    if os.path.exists(os.path.join(PROCESSED_DATA_DIR, 'X_train.pkl')):
        print("✓ Found preprocessed data. Loading...")
        data = load_processed_data()
    else:
        print("⚠ No preprocessed data found. Running preprocessing pipeline...")
        
        # Initialize preprocessor
        preprocessor = HeartFailurePreprocessor()
        
        # Load raw data
        df = preprocessor.load_data()
        
        # Run preprocessing
        data = preprocessor.fit_transform(df)
        
        # Save preprocessor and data
        preprocessor.save_preprocessor()
        save_processed_data(data)
    
    # Extract data
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    X_full = data['X_full']
    y_full = data['y_full']
    feature_names = data['feature_names']
    
    print(f"\n✓ Data loaded successfully")
    print(f"  Training set: {X_train.shape}")
    print(f"  Test set: {X_test.shape}")
    print(f"  Features: {feature_names}")
    
    # ========================================================================
    # STEP 2: GENETIC ALGORITHM FEATURE SELECTION
    # ========================================================================
    print_section("STEP 2: GENETIC ALGORITHM FEATURE SELECTION")
    
    # Check if GA results exist
    ga_results_path = os.path.join(RESULTS_DIR, 'ga_results.pkl')
    
    if os.path.exists(ga_results_path):
        print("✓ Found existing GA results. Loading...")
        from src.genetic_algorithm import GeneticFeatureSelector
        ga_results = GeneticFeatureSelector.load_results(ga_results_path)
    else:
        print("⚠ No GA results found. Running Genetic Algorithm...")
        
        # Run GA on training data
        ga_results = run_ga_feature_selection(
            X_train, y_train,
            feature_names=feature_names,
            config=GA_CONFIG,
            save=True
        )
    
    # Extract GA results
    selected_indices = ga_results['selected_indices']
    selected_features = ga_results['selected_features']
    ga_history = ga_results['history']
    
    print(f"\n✓ GA Feature Selection completed")
    print(f"  Best Fitness: {ga_results['best_fitness']:.4f}")
    print(f"  Selected {len(selected_indices)}/{len(feature_names)} features")
    print(f"  Selected features: {selected_features}")
    
    # Create GA-selected feature sets
    X_train_ga = X_train[:, selected_indices]
    X_test_ga = X_test[:, selected_indices]
    X_full_ga = X_full[:, selected_indices]
    
    # ========================================================================
    # STEP 3: MODEL TRAINING
    # ========================================================================
    print_section("STEP 3: MODEL TRAINING")
    
    # We'll train models on BOTH full features and GA-selected features
    # to compare the impact of feature selection
    
    models_full = {}
    models_ga = {}
    
    # Configuration for hyperparameter tuning
    # Set to False for faster execution during testing
    tune_hp = True
    
    print("\n>>> Training models with FULL features...")
    print("-" * 70)
    
    # Naive Bayes (Baseline)
    print("\n[1/5] Naive Bayes (Baseline)...")
    nb_full = train_naive_bayes(X_train, y_train, X_test, y_test, save=True)
    models_full['Naive Bayes'] = nb_full['model']
    
    # SVM
    print("\n[2/5] Support Vector Machine...")
    svm_full = train_svm(X_train, y_train, X_test, y_test, 
                         tune_hyperparameters=tune_hp, save=True)
    models_full['SVM'] = svm_full['model']
    
    # MLP
    print("\n[3/5] Multi-Layer Perceptron...")
    mlp_full = train_mlp(X_train, y_train, X_test, y_test,
                         tune_hyperparameters=tune_hp, save=True)
    models_full['MLP'] = mlp_full['model']
    
    # Random Forest
    print("\n[4/5] Random Forest...")
    rf_full = train_random_forest(X_train, y_train, X_test, y_test,
                                  tune_hyperparameters=tune_hp, save=True)
    models_full['Random Forest'] = rf_full['model']
    
    # XGBoost
    print("\n[5/5] XGBoost...")
    xgb_full = train_xgboost(X_train, y_train, X_test, y_test,
                             tune_hyperparameters=tune_hp, save=True)
    models_full['XGBoost'] = xgb_full['model']
    
    print("\n>>> Training models with GA-SELECTED features...")
    print("-" * 70)
    
    # Train same models with GA features
    # Note: We create new model instances for GA features
    
    print("\n[1/5] Naive Bayes (GA)...")
    nb_ga = train_naive_bayes(X_train_ga, y_train, X_test_ga, y_test, save=False)
    models_ga['Naive Bayes'] = nb_ga['model']
    
    print("\n[2/5] SVM (GA)...")
    svm_ga = train_svm(X_train_ga, y_train, X_test_ga, y_test,
                       tune_hyperparameters=tune_hp, save=False)
    models_ga['SVM'] = svm_ga['model']
    
    print("\n[3/5] MLP (GA)...")
    mlp_ga = train_mlp(X_train_ga, y_train, X_test_ga, y_test,
                       tune_hyperparameters=tune_hp, save=False)
    models_ga['MLP'] = mlp_ga['model']
    
    print("\n[4/5] Random Forest (GA)...")
    rf_ga = train_random_forest(X_train_ga, y_train, X_test_ga, y_test,
                                tune_hyperparameters=tune_hp, save=False)
    models_ga['Random Forest'] = rf_ga['model']
    
    print("\n[5/5] XGBoost (GA)...")
    xgb_ga = train_xgboost(X_train_ga, y_train, X_test_ga, y_test,
                           tune_hyperparameters=tune_hp, save=False)
    models_ga['XGBoost'] = xgb_ga['model']
    
    print("\n✓ All models trained successfully")
    
    # ========================================================================
    # STEP 4: MODEL EVALUATION
    # ========================================================================
    print_section("STEP 4: MODEL EVALUATION & COMPARISON")
    
    # Evaluate with full features
    print("\n>>> Evaluating models with FULL features...")
    evaluator_full = ModelEvaluator()
    comparison_full = evaluator_full.compare_models(models_full, X_test, y_test)
    
    # Evaluate with GA features
    print("\n>>> Evaluating models with GA-SELECTED features...")
    evaluator_ga = ModelEvaluator()
    comparison_ga = evaluator_ga.compare_models(models_ga, X_test_ga, y_test)
    
    # Create combined comparison table
    print("\n>>> COMBINED COMPARISON TABLE")
    print("="*70)
    
    comparison_combined = create_comparison_table(
        evaluator_full.results,
        evaluator_ga.results,
        list(models_full.keys())
    )
    
    print("\n" + comparison_combined.to_string(index=False))
    
    # Export results
    evaluator_full.export_results(
        os.path.join(METRICS_DIR, 'results_full_features.csv')
    )
    evaluator_ga.export_results(
        os.path.join(METRICS_DIR, 'results_ga_features.csv')
    )
    comparison_combined.to_csv(
        os.path.join(METRICS_DIR, 'comparison_full_vs_ga.csv'),
        index=False
    )
    
    # Save evaluator results
    evaluator_full.save_results(
        os.path.join(METRICS_DIR, 'evaluator_full.pkl')
    )
    evaluator_ga.save_results(
        os.path.join(METRICS_DIR, 'evaluator_ga.pkl')
    )
    
    # ========================================================================
    # STEP 5: VISUALIZATION
    # ========================================================================
    print_section("STEP 5: GENERATING VISUALIZATIONS")
    
    create_all_visualizations(
        ga_history=ga_history,
        ga_selected_features=selected_features,
        feature_names=feature_names,
        evaluator_full=evaluator_full,
        evaluator_ga=evaluator_ga,
        comparison_df_full=comparison_full,
        comparison_df_ga=comparison_ga,
        output_dir=FIGURES_DIR
    )
    
    # ========================================================================
    # STEP 6: SUMMARY & CONCLUSION
    # ========================================================================
    print_section("STEP 6: EXPERIMENT SUMMARY")
    
    # Find best model
    best_model_full = comparison_full.iloc[0]['Model']
    best_f1_full = comparison_full.iloc[0]['F1-Score']
    
    best_model_ga = comparison_ga.iloc[0]['Model']
    best_f1_ga = comparison_ga.iloc[0]['F1-Score']
    
    print("\n📊 EXPERIMENT RESULTS SUMMARY")
    print("="*70)
    print(f"\n✓ Dataset: Heart Failure Prediction ({X_full.shape[0]} samples)")
    print(f"✓ Original features: {len(feature_names)}")
    print(f"✓ GA-selected features: {len(selected_features)} ({len(selected_features)/len(feature_names)*100:.1f}%)")
    
    print(f"\n🏆 BEST MODEL WITH FULL FEATURES:")
    print(f"   Model: {best_model_full}")
    print(f"   F1-Score: {best_f1_full:.4f}")
    
    print(f"\n🏆 BEST MODEL WITH GA FEATURES:")
    print(f"   Model: {best_model_ga}")
    print(f"   F1-Score: {best_f1_ga:.4f}")
    
    improvement = best_f1_ga - best_f1_full
    if improvement > 0:
        print(f"\n📈 IMPROVEMENT: +{improvement:.4f} ({improvement/best_f1_full*100:.2f}%)")
    elif improvement < 0:
        print(f"\n📉 DEGRADATION: {improvement:.4f} ({improvement/best_f1_full*100:.2f}%)")
    else:
        print(f"\n➡️  NO CHANGE")
    
    print(f"\n📁 Results saved to:")
    print(f"   - Metrics: {METRICS_DIR}")
    print(f"   - Figures: {FIGURES_DIR}")
    print(f"   - Models: {MODELS_DIR}")
    
    # Execution time
    elapsed_time = time.time() - start_time
    print(f"\n⏱️  Total execution time: {elapsed_time/60:.2f} minutes")
    
    print_header("PIPELINE COMPLETED SUCCESSFULLY ✓")
    
    return {
        'data': data,
        'ga_results': ga_results,
        'models_full': models_full,
        'models_ga': models_ga,
        'evaluator_full': evaluator_full,
        'evaluator_ga': evaluator_ga,
        'comparison_full': comparison_full,
        'comparison_ga': comparison_ga,
        'comparison_combined': comparison_combined
    }


if __name__ == "__main__":
    results = main()
