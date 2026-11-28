import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

CT_COLOR = '#1f77b4'
T_COLOR = '#ff7f0e'

def evaluate_model(y_true, y_pred, y_proba=None, model=None, X_test=None, model_name: str = "Model"):
    """
    Comprehensive model evaluation.

    Args:
        y_true: Ground truth (0/1 or 'CT'/'T')
        y_pred: Predictions (0/1 or 'CT'/'T')
        y_proba: Predicted probabilities (optional, for calibration)
        model: Fitted model (optional, for importance)
        X_test: Test features (optional, for importance)
        model_name: Name for reporting

    Returns:
        Dictionary with metrics.
    """
    # Convert to numpy array for safe indexing
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)

    # Convert to 0/1 if needed
    if isinstance(y_true_arr[0], (str, np.str_)):
        y_true_enc = (y_true_arr == 'CT').astype(int)
    else:
        y_true_enc = y_true_arr

    if isinstance(y_pred_arr[0], (str, np.str_)):
        y_pred_enc = (y_pred_arr == 'CT').astype(int)
    else:
        y_pred_enc = y_pred_arr

    # Metrics
    accuracy = accuracy_score(y_true_enc, y_pred_enc)
    f1 = f1_score(y_true_enc, y_pred_enc, average='macro')
    cm = confusion_matrix(y_true_enc, y_pred_enc)

    results = {
        'model': model_name,
        'accuracy': float(accuracy),
        'f1_macro': float(f1),
        'confusion_matrix': cm.tolist(),
        'tn': int(cm[0, 0]),
        'fp': int(cm[0, 1]),
        'fn': int(cm[1, 0]),
        'tp': int(cm[1, 1]),
    }

    # Calibration (if probabilities provided)
    if y_proba is not None:
        results['calibration_proba'] = y_proba

    # Feature importance (if model and features provided)
    if model is not None and X_test is not None:
        try:
            # Try to get importance from model
            if hasattr(model, 'named_steps'):
                # Pipeline
                pipe_model = model
                estimator = pipe_model.named_steps.get('rf') or pipe_model.named_steps.get('dt') or pipe_model.named_steps.get('lr')
            else:
                estimator = model

            if hasattr(estimator, 'feature_importances_'):
                results['importances'] = estimator.feature_importances_.tolist()
            else:
                # Permutation importance (slower but works for all models)
                perm_imp = permutation_importance(model, X_test, y_true_enc, n_repeats=10, random_state=42)
                results['importances'] = perm_imp.importances_mean.tolist()
        except Exception as e:
            print(f"Could not compute importance: {e}")

    return results

def plot_confusion_matrices(results_list: list, output_path: str = "reports/figures/06_confusion_matrices.png"):
    """
    Plot confusion matrices for multiple models.

    Args:
        results_list: List of evaluation result dicts
        output_path: Path to save figure
    """
    n_models = len(results_list)
    fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))

    if n_models == 1:
        axes = [axes]

    for ax, result in zip(axes, results_list):
        cm = np.array(result['confusion_matrix'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False,
                    xticklabels=['T', 'CT'], yticklabels=['T', 'CT'])
        ax.set_title(f"{result['model']}\nAcc: {result['accuracy']:.3f}, F1: {result['f1_macro']:.3f}",
                    fontweight='bold')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"Saved {output_path}")
    plt.close()

def plot_calibration(y_true, y_proba_list: list, model_names: list,
                     output_path: str = "reports/figures/07_calibration.png"):
    """
    Plot calibration curves (predicted vs. actual probability).

    Args:
        y_true: Ground truth (0/1)
        y_proba_list: List of predicted probability arrays
        model_names: List of model names
        output_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    # Perfect calibration line
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration', linewidth=2)

    colors = ['steelblue', 'orange', 'green', 'red']
    for proba, name, color in zip(y_proba_list, model_names, colors[:len(y_proba_list)]):
        # Extract CT class probability (column 1)
        proba_ct = proba[:, 1] if proba.ndim > 1 else proba

        prob_true, prob_pred = calibration_curve(y_true, proba_ct, n_bins=10)
        ax.plot(prob_pred, prob_true, 'o-', label=name, linewidth=2, markersize=8, color=color)

    ax.set_xlabel('Predicted Probability (CT Win)', fontsize=11)
    ax.set_ylabel('Actual Frequency (CT Win)', fontsize=11)
    ax.set_title('Model Calibration: Predicted vs. Actual', fontsize=12, fontweight='bold')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.legend(loc='upper left')
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"Saved {output_path}")
    plt.close()

def plot_model_comparison(results_list: list, baseline_results: list,
                         output_path: str = "reports/figures/05_model_comparison.png"):
    """
    Compare model accuracies and F1 scores side-by-side.

    Args:
        results_list: Model results (ML classifiers)
        baseline_results: Baseline results (majority class, player count)
        output_path: Path to save figure
    """
    all_results = baseline_results + results_list

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    names = [r['model'] for r in all_results]
    accs = [r['accuracy'] for r in all_results]
    f1s = [r['f1_macro'] for r in all_results]

    # Mark baselines in lighter color
    colors = ['lightgray'] * len(baseline_results) + ['steelblue'] * len(results_list)

    axes[0].bar(names, accs, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('Accuracy', fontsize=11)
    axes[0].set_title('Model Comparison: Accuracy', fontsize=12, fontweight='bold')
    axes[0].set_ylim([0.4, 1.0])
    axes[0].axhline(0.5, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Random')
    axes[0].grid(axis='y', alpha=0.3)
    axes[0].tick_params(axis='x', rotation=45)

    axes[1].bar(names, f1s, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('Macro-F1', fontsize=11)
    axes[1].set_title('Model Comparison: Macro-F1', fontsize=12, fontweight='bold')
    axes[1].set_ylim([0.4, 1.0])
    axes[1].axhline(0.5, color='red', linestyle='--', linewidth=1, alpha=0.5, label='Random')
    axes[1].grid(axis='y', alpha=0.3)
    axes[1].tick_params(axis='x', rotation=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"Saved {output_path}")
    plt.close()


def plot_leakage_demo(train_set_size: int, test_set_size: int, potential_leak_pct: float = 2.5,
                      output_path: str = "reports/figures/08_leakage_demo.png"):
    """
    Demonstrate potential data leak risk (no round IDs available).

    Args:
        train_set_size: Number of training samples
        test_set_size: Number of test samples
        potential_leak_pct: Estimated leak risk percentage
        output_path: Path to save figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Visualization: train/test split with potential overlap
    categories = ['Train Set', 'Test Set', 'Potential\nOverlap\n(same rounds)']
    sizes = [train_set_size, test_set_size, int(test_set_size * potential_leak_pct / 100)]
    colors = ['steelblue', 'coral', 'red']

    bars = ax.bar(categories, sizes, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_ylabel('Number of Snapshots', fontsize=11)
    ax.set_title('Data Leak Risk: No Round IDs → Potential Train/Test Overlap', fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)

    # Annotate
    for bar, size in zip(bars, sizes):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(size):,}\n({size/train_set_size*100:.1f}% of train)',
                ha='center', va='bottom', fontsize=10)

    # Note
    ax.text(0.5, 0.05, f'Risk: ~{potential_leak_pct}% accuracy inflation (snapshots from same rounds in both sets)',
            transform=ax.transAxes, ha='center', fontsize=10, style='italic',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"Saved {output_path}")
    plt.close()


def plot_feature_importance(importance_scores: list, feature_names: list, model_name: str = "Random Forest",
                           output_path: str = "reports/figures/09_importance.png", top_n: int = 15):
    """
    Plot feature importance (permutation or built-in).

    Args:
        importance_scores: Array of importance values
        feature_names: List of feature names
        model_name: Name of model for title
        output_path: Path to save figure
        top_n: Show top N features
    """
    # Sort and select top N
    sorted_idx = np.argsort(importance_scores)[::-1][:top_n]
    top_features = [feature_names[i] for i in sorted_idx]
    top_scores = [importance_scores[i] for i in sorted_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(top_features)), top_scores, color='steelblue', alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=10)
    ax.set_xlabel('Importance Score', fontsize=11)
    ax.set_title(f'Top {top_n} Features — {model_name}', fontsize=12, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    print(f"Saved {output_path}")
    plt.close()
