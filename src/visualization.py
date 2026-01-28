"""
Visualization Module
====================

This module provides visualization functions for:
- GA convergence plots
- Feature importance
- ROC curves
- Confusion matrices
- Model comparison charts
- Feature selection visualization

Author: Nguyen Thanh Cong
Date: January 28, 2026
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import FIGURES_DIR, VISUALIZATION_CONFIG

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette(VISUALIZATION_CONFIG['color_palette'])


def setup_plot_style():
    """
    Setup matplotlib style
    """
    plt.rcParams['figure.dpi'] = VISUALIZATION_CONFIG['dpi']
    plt.rcParams['savefig.dpi'] = VISUALIZATION_CONFIG['dpi']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9


setup_plot_style()


# ============================================================================
# GENETIC ALGORITHM VISUALIZATION
# ============================================================================

def plot_ga_convergence(history, save_path=None, show=True):
    """
    Plot GA convergence (fitness over generations)
    
    Parameters:
    -----------
    history : dict
        GA history with 'generation', 'best_fitness', 'avg_fitness'
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    config = VISUALIZATION_CONFIG['ga_convergence']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    generations = history['generation']
    best_fitness = history['best_fitness']
    avg_fitness = history['avg_fitness']
    std_fitness = history['std_fitness']
    
    # Plot 1: Fitness over generations
    ax1.plot(generations, best_fitness, 
             marker='o', linewidth=config['linewidth'],
             label='Best Fitness', color='#2E86AB')
    ax1.plot(generations, avg_fitness,
             marker='s', linewidth=config['linewidth'],
             label='Average Fitness', color='#A23B72', alpha=0.7)
    ax1.fill_between(generations,
                      np.array(avg_fitness) - np.array(std_fitness),
                      np.array(avg_fitness) + np.array(std_fitness),
                      alpha=0.2, color='#A23B72')
    
    ax1.set_xlabel('Generation')
    ax1.set_ylabel('Fitness (F1-Score)')
    ax1.set_title('GA Convergence - Fitness Evolution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Number of features over generations
    best_features = history['best_features']
    ax2.plot(generations, best_features,
             marker='D', linewidth=config['linewidth'],
             color='#F18F01')
    ax2.set_xlabel('Generation')
    ax2.set_ylabel('Number of Selected Features')
    ax2.set_title('Feature Count Evolution')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ GA convergence plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_feature_selection(feature_names, selected_indices, save_path=None, show=True):
    """
    Visualize which features were selected by GA
    
    Parameters:
    -----------
    feature_names : list
        List of all feature names
    selected_indices : list
        Indices of selected features
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    # Create binary selection array
    selected = np.zeros(len(feature_names))
    selected[selected_indices] = 1
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#E63946' if s == 0 else '#06D6A0' for s in selected]
    bars = ax.barh(feature_names, selected, color=colors)
    
    ax.set_xlabel('Selected (1) / Not Selected (0)')
    ax.set_title(f'Feature Selection by Genetic Algorithm\n({len(selected_indices)}/{len(feature_names)} features selected)')
    ax.set_xlim(0, 1.2)
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, selected)):
        if val == 1:
            ax.text(1.05, i, '✓ Selected', va='center', fontsize=9, color='#06D6A0')
        else:
            ax.text(1.05, i, '✗ Not Selected', va='center', fontsize=9, color='#E63946')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ Feature selection plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ============================================================================
# MODEL EVALUATION VISUALIZATION
# ============================================================================

def plot_confusion_matrix(y_true, y_pred, model_name='Model', 
                          save_path=None, show=True):
    """
    Plot confusion matrix
    
    Parameters:
    -----------
    y_true : np.ndarray
        True labels
    y_pred : np.ndarray
        Predicted labels
    model_name : str
        Name of the model
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    config = VISUALIZATION_CONFIG['confusion_matrix']
    
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=config['figsize'])
    
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=['No Disease', 'Disease']
    )
    disp.plot(cmap=config['cmap'], ax=ax, colorbar=True)
    
    ax.set_title(f'Confusion Matrix - {model_name}')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_roc_curves(roc_data_dict, save_path=None, show=True):
    """
    Plot ROC curves for multiple models
    
    Parameters:
    -----------
    roc_data_dict : dict
        Dictionary of {model_name: roc_data}
        where roc_data contains 'fpr', 'tpr', 'auc'
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    config = VISUALIZATION_CONFIG['roc_curve']
    
    fig, ax = plt.subplots(figsize=config['figsize'])
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#06D6A0']
    
    for i, (model_name, roc_data) in enumerate(roc_data_dict.items()):
        color = colors[i % len(colors)]
        ax.plot(roc_data['fpr'], roc_data['tpr'],
                linewidth=config['linewidth'],
                label=f"{model_name} (AUC = {roc_data['auc']:.3f})",
                color=color)
    
    # Diagonal line (random classifier)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
    
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curves Comparison')
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ ROC curves saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_metrics_comparison(comparison_df, save_path=None, show=True):
    """
    Plot comparison of multiple metrics across models
    
    Parameters:
    -----------
    comparison_df : pd.DataFrame
        DataFrame with columns: Model, Accuracy, Precision, Recall, F1-Score, ROC-AUC
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    
    for i, metric in enumerate(metrics):
        if metric in comparison_df.columns:
            ax = axes[i]
            
            # Sort by metric value
            data = comparison_df.sort_values(metric, ascending=False)
            
            bars = ax.barh(data['Model'], data[metric])
            
            # Color bars
            colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(data)))
            for bar, color in zip(bars, colors):
                bar.set_color(color)
            
            ax.set_xlabel(metric)
            ax.set_title(f'{metric} Comparison')
            ax.set_xlim(0, 1.0)
            
            # Add value labels
            for j, (idx, row) in enumerate(data.iterrows()):
                value = row[metric]
                if not np.isnan(value):
                    ax.text(value + 0.01, j, f'{value:.3f}', 
                           va='center', fontsize=8)
    
    # Hide last subplot if odd number of metrics
    if len(metrics) % 2 != 0:
        axes[-1].axis('off')
    
    plt.suptitle('Model Performance Comparison', fontsize=14, y=1.00)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ Metrics comparison saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_full_vs_ga_comparison(results_full, results_ga, model_names,
                                save_path=None, show=True):
    """
    Compare performance with full features vs GA-selected features
    
    Parameters:
    -----------
    results_full : dict
        Results with full features
    results_ga : dict
        Results with GA-selected features
    model_names : list
        List of model names
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    metrics = ['accuracy', 'f1', 'roc_auc']
    metric_labels = ['Accuracy', 'F1-Score', 'ROC-AUC']
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    x = np.arange(len(model_names))
    width = 0.35
    
    for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
        ax = axes[i]
        
        # Extract values
        values_full = [results_full.get(m, {}).get(metric, 0) for m in model_names]
        values_ga = [results_ga.get(m, {}).get(metric, 0) for m in model_names]
        
        # Plot bars
        bars1 = ax.bar(x - width/2, values_full, width, label='Full Features',
                      color='#2E86AB', alpha=0.8)
        bars2 = ax.bar(x + width/2, values_ga, width, label='GA Features',
                      color='#F18F01', alpha=0.8)
        
        ax.set_ylabel(label)
        ax.set_title(f'{label} Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(0, 1.0)
        ax.grid(True, axis='y', alpha=0.3)
        
        # Add value labels
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                           f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.suptitle('Performance Comparison: Full Features vs GA-Selected Features',
                fontsize=14, y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ Full vs GA comparison saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ============================================================================
# FEATURE IMPORTANCE VISUALIZATION
# ============================================================================

def plot_feature_importance(model, feature_names, model_name='Model',
                            top_n=None, save_path=None, show=True):
    """
    Plot feature importance for tree-based models
    
    Parameters:
    -----------
    model : sklearn estimator
        Trained model with feature_importances_ attribute
    feature_names : list
        List of feature names
    model_name : str
        Name of the model
    top_n : int, optional
        Show only top N features
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    if not hasattr(model, 'feature_importances_'):
        print(f"⚠ Model {model_name} does not have feature_importances_ attribute")
        return
    
    config = VISUALIZATION_CONFIG['feature_importance']
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    if top_n:
        indices = indices[:top_n]
    
    selected_features = [feature_names[i] for i in indices]
    selected_importances = importances[indices]
    
    fig, ax = plt.subplots(figsize=config['figsize'])
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(selected_features)))
    bars = ax.barh(selected_features, selected_importances, color=colors)
    
    ax.set_xlabel('Importance')
    ax.set_title(f'Feature Importance - {model_name}')
    ax.invert_yaxis()
    
    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, selected_importances)):
        ax.text(val + 0.005, i, f'{val:.3f}', va='center', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, bbox_inches='tight')
        print(f"✓ Feature importance plot saved to {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


# ============================================================================
# COMPREHENSIVE VISUALIZATION
# ============================================================================

def create_all_visualizations(ga_history, ga_selected_features, feature_names,
                              evaluator_full, evaluator_ga, comparison_df_full,
                              comparison_df_ga, output_dir=None):
    """
    Create all visualization plots and save them
    
    Parameters:
    -----------
    ga_history : dict
        GA convergence history
    ga_selected_features : list
        GA-selected feature names
    feature_names : list
        All feature names
    evaluator_full : ModelEvaluator
        Evaluator with full features results
    evaluator_ga : ModelEvaluator
        Evaluator with GA features results
    comparison_df_full : pd.DataFrame
        Comparison table for full features
    comparison_df_ga : pd.DataFrame
        Comparison table for GA features
    output_dir : str, optional
        Directory to save figures
    """
    if output_dir is None:
        output_dir = FIGURES_DIR
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "="*60)
    print("GENERATING ALL VISUALIZATIONS")
    print("="*60)
    
    # 1. GA Convergence
    print("\n[1/6] GA Convergence Plot...")
    plot_ga_convergence(
        ga_history,
        save_path=os.path.join(output_dir, 'ga_convergence.png'),
        show=False
    )
    
    # 2. Feature Selection
    print("[2/6] Feature Selection Plot...")
    selected_indices = [feature_names.index(f) for f in ga_selected_features]
    plot_feature_selection(
        feature_names,
        selected_indices,
        save_path=os.path.join(output_dir, 'feature_selection.png'),
        show=False
    )
    
    # 3. Metrics Comparison (Full)
    print("[3/6] Metrics Comparison (Full Features)...")
    plot_metrics_comparison(
        comparison_df_full,
        save_path=os.path.join(output_dir, 'metrics_comparison_full.png'),
        show=False
    )
    
    # 4. Metrics Comparison (GA)
    print("[4/6] Metrics Comparison (GA Features)...")
    plot_metrics_comparison(
        comparison_df_ga,
        save_path=os.path.join(output_dir, 'metrics_comparison_ga.png'),
        show=False
    )
    
    # 5. Full vs GA Comparison
    print("[5/6] Full vs GA Comparison...")
    model_names = list(evaluator_full.results.keys())
    plot_full_vs_ga_comparison(
        evaluator_full.results,
        evaluator_ga.results,
        model_names,
        save_path=os.path.join(output_dir, 'full_vs_ga_comparison.png'),
        show=False
    )
    
    # 6. ROC Curves
    print("[6/6] ROC Curves...")
    roc_data_dict = {}
    for model_name in model_names:
        try:
            roc_data = evaluator_full.get_roc_data(model_name)
            roc_data_dict[model_name] = roc_data
        except:
            pass
    
    if roc_data_dict:
        plot_roc_curves(
            roc_data_dict,
            save_path=os.path.join(output_dir, 'roc_curves.png'),
            show=False
        )
    
    print("\n" + "="*60)
    print(f"✓ ALL VISUALIZATIONS SAVED TO {output_dir}")
    print("="*60)


# ============================================================================
# MAIN EXECUTION (for testing)
# ============================================================================
if __name__ == "__main__":
    print("="*60)
    print("TESTING VISUALIZATION MODULE")
    print("="*60)
    
    # Create dummy data for testing
    dummy_history = {
        'generation': list(range(20)),
        'best_fitness': [0.6 + i*0.015 for i in range(20)],
        'avg_fitness': [0.55 + i*0.01 for i in range(20)],
        'std_fitness': [0.05] * 20,
        'best_features': [8, 7, 7, 6, 6, 6, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4]
    }
    
    feature_names = ['Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol',
                    'FastingBS', 'RestingECG', 'MaxHR', 'ExerciseAngina',
                    'Oldpeak', 'ST_Slope']
    
    selected_indices = [0, 2, 3, 7, 10]
    
    # Test plots
    print("\nTesting GA convergence plot...")
    plot_ga_convergence(dummy_history, show=False)
    
    print("Testing feature selection plot...")
    plot_feature_selection(feature_names, selected_indices, show=False)
    
    print("\n" + "="*60)
    print("VISUALIZATION TEST COMPLETED")
    print("="*60)
