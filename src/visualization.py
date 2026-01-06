"""
CAN 2025 Prediction Dashboard
==============================
Beautiful, colorful, and minimalist dashboard for displaying predictions.

Features:
- Modern gradient color schemes
- Clean minimalist design
- Interactive visualizations
- Professional charts
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from typing import Dict, List, Optional
import os
import warnings
warnings.filterwarnings('ignore')

# Modern color palette
COLORS = {
    'primary': '#6366F1',      # Indigo
    'secondary': '#8B5CF6',    # Purple
    'accent': '#EC4899',       # Pink
    'success': '#10B981',      # Emerald
    'warning': '#F59E0B',      # Amber
    'danger': '#EF4444',       # Red
    'dark': '#1F2937',         # Gray 800
    'light': '#F9FAFB',        # Gray 50
    'gold': '#FFD700',
    'silver': '#C0C0C0',
    'bronze': '#CD7F32',
}

# Gradient colors for teams
TEAM_GRADIENT = [
    '#6366F1', '#7C3AED', '#8B5CF6', '#A855F7', '#C084FC',
    '#D946EF', '#EC4899', '#F43F5E', '#FB7185', '#FDA4AF',
    '#10B981', '#34D399', '#6EE7B7', '#A7F3D0', '#D1FAE5',
    '#F59E0B', '#FBBF24', '#FCD34D', '#FDE68A', '#FEF3C7',
    '#3B82F6', '#60A5FA', '#93C5FD', '#BFDBFE', '#DBEAFE',
    '#EF4444', '#F87171'
]

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


def setup_style():
    """Set up modern minimalist style for all plots."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Helvetica Neue', 'Arial', 'DejaVu Sans'],
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'grid.alpha': 0.3,
        'grid.linestyle': '--',
    })


def create_prediction_chart(predictions: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a beautiful horizontal bar chart for predictions.
    
    Parameters
    ----------
    predictions : pd.DataFrame
        DataFrame with team predictions
    save_path : str, optional
        Path to save the figure
    """
    setup_style()
    
    fig, ax = plt.subplots(figsize=(14, 12))
    
    # Sort by ensemble prediction
    df = predictions.sort_values('ensemble', ascending=True).tail(15)
    
    # Create gradient colors
    n_teams = len(df)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, n_teams))
    
    # Create horizontal bars
    bars = ax.barh(range(n_teams), df['ensemble'], color=colors, height=0.7, edgecolor='white', linewidth=0.5)
    
    # Add team names
    ax.set_yticks(range(n_teams))
    ax.set_yticklabels(df['team'], fontsize=12, fontweight='medium')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, df['ensemble'])):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{val:.1f}%', va='center', fontsize=10, fontweight='bold', color=COLORS['dark'])
    
    # Add rank labels for top 3
    medals = ['1st', '2nd', '3rd']
    for i, medal in enumerate(medals):
        if n_teams - 1 - i >= 0:
            ax.text(-1.5, n_teams - 1 - i, medal, fontsize=12, va='center', ha='center', fontweight='bold')
    
    # Styling
    ax.set_xlabel('Win Probability (%)', fontsize=12, fontweight='bold', color=COLORS['dark'])
    ax.set_title('CAN 2025 Winner Predictions\nTop 15 Teams', fontsize=16, fontweight='bold', 
                 color=COLORS['dark'], pad=20)
    
    ax.set_xlim(0, df['ensemble'].max() * 1.15)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Chart saved to {save_path}")
    
    return fig


def create_model_comparison(predictions: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a comparison chart showing predictions from all 3 models.
    """
    setup_style()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    
    models = ['random_forest', 'gradient_boosting', 'neural_network']
    titles = ['Random Forest', 'Gradient Boosting', 'Neural Network']
    colors_list = [COLORS['primary'], COLORS['secondary'], COLORS['accent']]
    
    # Top 10 for each model
    for ax, model, title, color in zip(axes, models, titles, colors_list):
        df = predictions.nlargest(10, model)[['team', model]].sort_values(model, ascending=True)
        
        bars = ax.barh(range(len(df)), df[model], color=color, alpha=0.85, height=0.7)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df['team'], fontsize=10)
        
        # Add values
        for bar, val in zip(bars, df[model]):
            ax.text(val + 0.2, bar.get_y() + bar.get_height()/2, 
                    f'{val:.1f}%', va='center', fontsize=9, fontweight='bold')
        
        ax.set_title(title, fontsize=13, fontweight='bold', color=COLORS['dark'], pad=15)
        ax.set_xlabel('Probability (%)', fontsize=10)
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    
    fig.suptitle('Model Comparison - Top 10 Predictions', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def create_team_radar(feature_matrix: pd.DataFrame, teams: List[str], save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a radar chart comparing selected teams.
    """
    setup_style()
    
    # Select features for radar
    features = ['fifa_rank_normalized', 'win_rate', 'form_5', 'points_per_game', 
                'goals_per_game', 'clean_sheet_rate']
    feature_labels = ['FIFA Rank', 'Win Rate', 'Form', 'Points/Game', 'Goals/Game', 'Clean Sheets']
    
    # Filter to selected teams
    df = feature_matrix[feature_matrix['team'].isin(teams)].copy()
    
    # Normalize features to 0-1
    for feat in features:
        if feat in df.columns:
            min_val = df[feat].min()
            max_val = df[feat].max()
            if max_val > min_val:
                df[feat] = (df[feat] - min_val) / (max_val - min_val)
            else:
                df[feat] = 0.5
    
    # Set up radar chart
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    colors_radar = [COLORS['primary'], COLORS['accent'], COLORS['success'], 
                    COLORS['warning'], COLORS['secondary']]
    
    for idx, (_, row) in enumerate(df.iterrows()):
        values = [row[f] if f in df.columns else 0 for f in features]
        values += values[:1]
        
        color = colors_radar[idx % len(colors_radar)]
        ax.plot(angles, values, 'o-', linewidth=2.5, label=row['team'], color=color)
        ax.fill(angles, values, alpha=0.15, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(feature_labels, fontsize=11, fontweight='medium')
    ax.set_ylim(0, 1)
    
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1), fontsize=11, frameon=True)
    ax.set_title('Team Comparison - Performance Metrics', fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def create_feature_importance(importance_df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a beautiful feature importance chart.
    """
    setup_style()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Top 15 features
    df = importance_df.nlargest(15, 'importance').sort_values('importance', ascending=True)
    
    # Create gradient colors
    colors = plt.cm.plasma(np.linspace(0.2, 0.8, len(df)))
    
    bars = ax.barh(range(len(df)), df['importance'] * 100, color=colors, height=0.7)
    
    ax.set_yticks(range(len(df)))
    ax.set_yticklabels(df['feature'].str.replace('_', ' ').str.title(), fontsize=10)
    
    for bar, val in zip(bars, df['importance'] * 100):
        ax.text(val + 0.3, bar.get_y() + bar.get_height()/2, 
                f'{val:.1f}%', va='center', fontsize=9, fontweight='bold')
    
    ax.set_xlabel('Importance (%)', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance\nWhat Matters Most for Predictions', fontsize=14, 
                 fontweight='bold', pad=20)
    
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def create_match_prediction_card(match_result: Dict, save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a beautiful match prediction card.
    """
    setup_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    
    # Background
    bg = FancyBboxPatch((0.2, 0.2), 9.6, 5.6, boxstyle="round,pad=0.1,rounding_size=0.3",
                        facecolor='#F8FAFC', edgecolor=COLORS['primary'], linewidth=3)
    ax.add_patch(bg)
    
    # Title
    ax.text(5, 5.2, 'Match Prediction', fontsize=18, fontweight='bold', 
            ha='center', color=COLORS['dark'])
    
    # Team names
    ax.text(2.5, 3.5, match_result['team1'], fontsize=16, fontweight='bold', 
            ha='center', color=COLORS['primary'])
    ax.text(5, 3.5, 'VS', fontsize=14, fontweight='bold', ha='center', color=COLORS['dark'])
    ax.text(7.5, 3.5, match_result['team2'], fontsize=16, fontweight='bold', 
            ha='center', color=COLORS['accent'])
    
    # Probabilities
    ax.text(2.5, 2.3, f"{match_result['team1_win']}%", fontsize=24, fontweight='bold', 
            ha='center', color=COLORS['success'])
    ax.text(5, 2.3, f"{match_result['draw']}%", fontsize=20, fontweight='bold', 
            ha='center', color=COLORS['warning'])
    ax.text(7.5, 2.3, f"{match_result['team2_win']}%", fontsize=24, fontweight='bold', 
            ha='center', color=COLORS['success'])
    
    # Labels
    ax.text(2.5, 1.5, 'WIN', fontsize=10, ha='center', color=COLORS['dark'])
    ax.text(5, 1.5, 'DRAW', fontsize=10, ha='center', color=COLORS['dark'])
    ax.text(7.5, 1.5, 'WIN', fontsize=10, ha='center', color=COLORS['dark'])
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    
    return fig


def create_full_dashboard(predictions: pd.DataFrame, feature_matrix: pd.DataFrame, 
                          importance_df: pd.DataFrame, save_path: Optional[str] = None) -> plt.Figure:
    """
    Create a comprehensive dashboard with all visualizations.
    """
    setup_style()
    
    fig = plt.figure(figsize=(20, 24))
    
    # Create grid
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 0.8], hspace=0.3, wspace=0.25)
    
    # 1. Main predictions chart (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    df = predictions.nlargest(12, 'ensemble').sort_values('ensemble', ascending=True)
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(df)))
    bars = ax1.barh(range(len(df)), df['ensemble'], color=colors, height=0.7)
    ax1.set_yticks(range(len(df)))
    ax1.set_yticklabels(df['team'], fontsize=10)
    for bar, val in zip(bars, df['ensemble']):
        ax1.text(val + 0.2, bar.get_y() + bar.get_height()/2, f'{val:.1f}%', va='center', fontsize=9)
    ax1.set_title('Top 12 Predictions', fontsize=14, fontweight='bold', pad=15)
    ax1.set_xlabel('Win Probability (%)')
    ax1.spines['left'].set_visible(False)
    
    # 2. Podium (top right)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis('off')
    top3 = predictions.nlargest(3, 'ensemble')
    medals = ['1st', '2nd', '3rd']
    colors_podium = [COLORS['gold'], COLORS['silver'], COLORS['bronze']]
    positions = [(0.5, 0.7), (0.2, 0.4), (0.8, 0.4)]
    sizes = [80, 60, 60]
    
    for i, (_, row) in enumerate(top3.iterrows()):
        x, y = positions[i]
        ax2.text(x, y + 0.15, medals[i], fontsize=20, ha='center', va='center', fontweight='bold')
        ax2.text(x, y - 0.1, row['team'], fontsize=14, fontweight='bold', ha='center', color=COLORS['dark'])
        ax2.text(x, y - 0.2, f"{row['ensemble']:.1f}%", fontsize=12, ha='center', color=colors_podium[i])
    
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_title('Podium Predictions', fontsize=14, fontweight='bold', pad=15)
    
    # 3. Model comparison (middle row)
    models = ['random_forest', 'gradient_boosting', 'neural_network']
    titles = ['Random Forest', 'Gradient Boosting', 'Neural Network']
    colors_models = [COLORS['primary'], COLORS['secondary'], COLORS['accent']]
    
    ax3a = fig.add_subplot(gs[1, 0])
    ax3b = fig.add_subplot(gs[1, 1])
    
    # Heatmap of model predictions
    top10 = predictions.nlargest(10, 'ensemble')
    heatmap_data = top10[models].values
    
    im = ax3a.imshow(heatmap_data, cmap='YlOrRd', aspect='auto')
    ax3a.set_yticks(range(len(top10)))
    ax3a.set_yticklabels(top10['team'], fontsize=10)
    ax3a.set_xticks(range(3))
    ax3a.set_xticklabels(['RF', 'GB', 'NN'], fontsize=10)
    
    for i in range(len(top10)):
        for j in range(3):
            val = heatmap_data[i, j]
            color = 'white' if val > 5 else 'black'
            ax3a.text(j, i, f'{val:.1f}', ha='center', va='center', fontsize=9, color=color)
    
    ax3a.set_title('Model Predictions Heatmap', fontsize=14, fontweight='bold', pad=15)
    plt.colorbar(im, ax=ax3a, label='Win %')
    
    # Model agreement
    agreement = predictions[models].std(axis=1)
    df_agree = predictions.copy()
    df_agree['disagreement'] = agreement
    df_agree = df_agree.nlargest(10, 'ensemble').sort_values('disagreement')
    
    colors_agree = plt.cm.RdYlGn_r(df_agree['disagreement'] / df_agree['disagreement'].max())
    ax3b.barh(range(len(df_agree)), df_agree['disagreement'], color=colors_agree, height=0.7)
    ax3b.set_yticks(range(len(df_agree)))
    ax3b.set_yticklabels(df_agree['team'], fontsize=10)
    ax3b.set_title('Model Disagreement (Lower = More Confident)', fontsize=14, fontweight='bold', pad=15)
    ax3b.set_xlabel('Standard Deviation')
    ax3b.spines['left'].set_visible(False)
    
    # 4. Feature importance (bottom left)
    ax4 = fig.add_subplot(gs[2, 0])
    top_features = importance_df.nlargest(10, 'importance').sort_values('importance', ascending=True)
    colors_feat = plt.cm.plasma(np.linspace(0.2, 0.8, len(top_features)))
    ax4.barh(range(len(top_features)), top_features['importance'] * 100, color=colors_feat, height=0.7)
    ax4.set_yticks(range(len(top_features)))
    ax4.set_yticklabels(top_features['feature'].str.replace('_', ' ').str.title(), fontsize=10)
    ax4.set_title('Feature Importance', fontsize=14, fontweight='bold', pad=15)
    ax4.set_xlabel('Importance (%)')
    ax4.spines['left'].set_visible(False)
    
    # 5. Radar chart for top 5 teams (bottom right)
    ax5 = fig.add_subplot(gs[2, 1], polar=True)
    
    features = ['fifa_rank_normalized', 'win_rate', 'form_5', 'points_per_game', 
                'goals_per_game', 'clean_sheet_rate']
    feature_labels = ['FIFA Rank', 'Win Rate', 'Form', 'PPG', 'Goals/Game', 'Clean Sheets']
    
    top5_teams = predictions.nlargest(5, 'ensemble')['team'].tolist()
    df_radar = feature_matrix[feature_matrix['team'].isin(top5_teams)].copy()
    
    # Normalize
    for feat in features:
        if feat in df_radar.columns:
            min_v, max_v = df_radar[feat].min(), df_radar[feat].max()
            if max_v > min_v:
                df_radar[feat] = (df_radar[feat] - min_v) / (max_v - min_v)
            else:
                df_radar[feat] = 0.5
    
    angles = np.linspace(0, 2 * np.pi, len(features), endpoint=False).tolist()
    angles += angles[:1]
    
    colors_radar = [COLORS['primary'], COLORS['accent'], COLORS['success'], COLORS['warning'], COLORS['secondary']]
    
    for idx, team in enumerate(top5_teams):
        row = df_radar[df_radar['team'] == team].iloc[0]
        values = [row[f] if f in df_radar.columns else 0 for f in features]
        values += values[:1]
        ax5.plot(angles, values, 'o-', linewidth=2, label=team, color=colors_radar[idx])
        ax5.fill(angles, values, alpha=0.1, color=colors_radar[idx])
    
    ax5.set_xticks(angles[:-1])
    ax5.set_xticklabels(feature_labels, fontsize=9)
    ax5.legend(loc='upper right', bbox_to_anchor=(1.35, 1), fontsize=9)
    ax5.set_title('Top 5 Teams Comparison', fontsize=14, fontweight='bold', pad=20)
    
    # 6. Bottom info bar
    ax6 = fig.add_subplot(gs[3, :])
    ax6.axis('off')
    
    info_text = f"""
    CAN 2025 (Morocco)  |  27 Qualified Teams  |  3 ML Models (Random Forest, Gradient Boosting, Neural Network)
    
    Top Prediction: {predictions.iloc[0]['team']} ({predictions.iloc[0]['ensemble']:.1f}%)  |  
    Runner-up: {predictions.iloc[1]['team']} ({predictions.iloc[1]['ensemble']:.1f}%)  |
    Third: {predictions.iloc[2]['team']} ({predictions.iloc[2]['ensemble']:.1f}%)
    """
    
    ax6.text(0.5, 0.5, info_text, ha='center', va='center', fontsize=12, 
             color=COLORS['dark'], linespacing=1.8,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='#F1F5F9', edgecolor=COLORS['primary'], alpha=0.8))
    
    # Main title
    fig.suptitle('CAN 2025 PREDICTION DASHBOARD', fontsize=24, fontweight='bold', 
                 color=COLORS['dark'], y=0.98)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
        print(f"Dashboard saved to {save_path}")
    
    return fig


def generate_all_visualizations(predictor) -> None:
    """Generate all visualizations from a trained predictor."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("\nGenerating visualizations...")
    
    # Get predictions (run if not already done)
    if isinstance(predictor.predictions, pd.DataFrame) and not predictor.predictions.empty:
        predictions = predictor.predictions
    elif isinstance(predictor.predictions, dict) and predictor.predictions:
        predictions = predictor.predictions
    else:
        predictions = predictor.predict()
    
    feature_matrix = predictor.feature_matrix
    importance = predictor.get_feature_importance()
    
    # 1. Main prediction chart
    create_prediction_chart(predictions, os.path.join(OUTPUT_DIR, 'predictions.png'))
    
    # 2. Model comparison
    create_model_comparison(predictions, os.path.join(OUTPUT_DIR, 'model_comparison.png'))
    
    # 3. Team radar for top 5
    top5 = predictions.nlargest(5, 'ensemble')['team'].tolist()
    create_team_radar(feature_matrix, top5, os.path.join(OUTPUT_DIR, 'team_radar.png'))
    
    # 4. Feature importance
    create_feature_importance(importance, os.path.join(OUTPUT_DIR, 'feature_importance.png'))
    
    # 5. Full dashboard
    create_full_dashboard(predictions, feature_matrix, importance, 
                          os.path.join(OUTPUT_DIR, 'full_dashboard.png'))
    
    print(f"\nAll visualizations saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    # Test with sample data
    print("Testing visualization module...")
    
    from models import CAN2025Predictor
    
    predictor = CAN2025Predictor()
    predictor.load_data()
    predictor.train_all_models()
    
    generate_all_visualizations(predictor)
