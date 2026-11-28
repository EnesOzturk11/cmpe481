import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.data import load_raw_data, validate_and_filter
from src.features import FeatureEngineer

# Colorblind-safe palette: teal for CT, orange for T
CT_COLOR = '#1f77b4'
T_COLOR = '#ff7f0e'


def plot_class_balance(filtered_df: pd.DataFrame, output_path: str = "reports/figures/02_class_balance.png"):
    """Class balance in filtered subset: overall and by map."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Overall distribution
    counts = filtered_df['round_winner'].value_counts()
    ct_count = counts.get('CT', 0)
    t_count = counts.get('T', 0)

    axes[0].bar(['CT', 'T'], [ct_count, t_count], color=[CT_COLOR, T_COLOR],
                alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('Overall Class Balance (10,858 rows)', fontsize=12, fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3, linestyle='--')

    # By map
    map_dist = filtered_df.groupby(['map', 'round_winner']).size().unstack(fill_value=0)
    if 'CT' in map_dist.columns and 'T' in map_dist.columns:
        map_dist[['CT', 'T']].plot(kind='bar', ax=axes[1], color=[CT_COLOR, T_COLOR],
                                    alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1].set_ylabel('Count', fontsize=11)
    axes[1].set_xlabel('Map', fontsize=11)
    axes[1].set_title('Class Balance by Map', fontsize=12, fontweight='bold')
    axes[1].legend(title='Winner', loc='upper right')
    axes[1].grid(axis='y', alpha=0.3, linestyle='--')
    plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45, ha='right')

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_path}")


def plot_selection_effect(full_df: pd.DataFrame, filtered_df: pd.DataFrame,
                         output_path: str = "reports/figures/03_selection_effect.png"):
    """Selection effect: fraction of file-order rounds in [74,76] window by map."""
    # Count file-order rounds per map (run-length encode on (map, ct_score, t_score))
    full_df_copy = full_df.copy()

    # Mark round changes: score changes OR map changes
    score_changed = ((full_df_copy['ct_score'] != full_df_copy['ct_score'].shift()) |
                     (full_df_copy['t_score'] != full_df_copy['t_score'].shift()) |
                     (full_df_copy['map'] != full_df_copy['map'].shift()))
    score_changed.iloc[0] = True  # First row is always a new round

    full_df_copy['round_id'] = score_changed.cumsum()
    full_rounds_per_map = full_df_copy.groupby('map')['round_id'].nunique()

    # Count filtered rounds per map
    filtered_rounds_per_map = filtered_df.groupby('map').size()

    # Selection rate
    selection_effect = (filtered_rounds_per_map / full_rounds_per_map * 100).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    selection_effect.plot(kind='barh', ax=ax, color='steelblue', alpha=0.7,
                         edgecolor='black', linewidth=1.5)
    ax.set_xlabel('Selection Rate (%)', fontsize=11)
    ax.set_title('Selection Effect: % of Rounds with [74,76] Snapshot', fontsize=12, fontweight='bold')
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    # Annotate
    for i, v in enumerate(selection_effect.values):
        ax.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_path}")


def plot_top_predictors(filtered_df: pd.DataFrame,
                       output_path: str = "reports/figures/04_top_predictors.png"):
    """Top predictive features: correlation with CT win."""
    fe = FeatureEngineer()
    fe.fit(filtered_df)
    X_eng = fe.transform(filtered_df)

    # Keep only numeric columns for correlation
    X_eng_numeric = X_eng.select_dtypes(include=[np.number])

    # Encode target as 0/1 (CT=1, T=0)
    y = (filtered_df['round_winner'] == 'CT').astype(int)

    # Correlation with target (absolute value)
    correlations = X_eng_numeric.corrwith(y).abs().sort_values(ascending=False).head(12)

    fig, ax = plt.subplots(figsize=(10, 6))
    correlations.plot(kind='barh', ax=ax, color='steelblue', alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.set_xlabel('Absolute Correlation with CT Win', fontsize=11)
    ax.set_title('Top 12 Predictive Features', fontsize=12, fontweight='bold')
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_path}")


def plot_map_winrates(filtered_df: pd.DataFrame,
                     output_path: str = "reports/figures/05_map_winrates.png"):
    """CT win rate by map."""
    ct_winrate = filtered_df.groupby('map').apply(
        lambda g: (g['round_winner'] == 'CT').sum() / len(g) * 100
    ).sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ct_winrate.plot(kind='barh', ax=ax, color=CT_COLOR, alpha=0.7, edgecolor='black', linewidth=1.5)
    ax.axvline(50, color='red', linestyle='--', linewidth=2, label='Balanced (50%)')
    ax.set_xlabel('CT Win Rate (%)', fontsize=11)
    ax.set_title('CT Win Rate by Map (Selection Bias Note)', fontsize=12, fontweight='bold')
    ax.set_xlim([40, 65])
    ax.legend(fontsize=10)
    ax.grid(axis='x', alpha=0.3, linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"Saved {output_path}")


def generate_eda():
    """Generate all EDA figures and stats."""
    print("Loading data...")
    full_df = load_raw_data()
    filtered_df = validate_and_filter(full_df)

    print("Generating figures...")
    plot_class_balance(filtered_df)
    plot_selection_effect(full_df, filtered_df)
    plot_top_predictors(filtered_df)
    plot_map_winrates(filtered_df)

    # Summary stats
    print("\n=== Exploratory Data Analysis Summary ===")
    ct_count = (filtered_df['round_winner'] == 'CT').sum()
    t_count = (filtered_df['round_winner'] == 'T').sum()
    print(f"Filtered dataset: {filtered_df.shape[0]} rows × {filtered_df.shape[1]} columns")
    print(f"Class balance: CT={ct_count} ({ct_count/len(filtered_df)*100:.1f}%), T={t_count} ({t_count/len(filtered_df)*100:.1f}%)")
    print(f"Maps: {filtered_df['map'].nunique()} unique")
    print(f"Selection effect: {len(filtered_df)}/18703 file-order rounds = {len(filtered_df)/18703*100:.1f}%")


if __name__ == '__main__':
    generate_eda()
