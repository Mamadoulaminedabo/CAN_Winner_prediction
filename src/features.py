"""
Feature Engineering Module
===========================
Functions to create features for the prediction model.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime


def compute_team_stats(df: pd.DataFrame, team: str, n_matches: int = 10) -> Dict:
    """
    Compute statistics for a team based on recent matches.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data with results
    team : str
        Team name
    n_matches : int
        Number of recent matches to consider
    
    Returns
    -------
    Dict
        Dictionary of team statistics
    """
    # Get team matches
    mask = (df['home_team'] == team) | (df['away_team'] == team)
    team_matches = df[mask].sort_values('date', ascending=False).head(n_matches)
    
    if len(team_matches) == 0:
        return {
            'matches_played': 0,
            'wins': 0,
            'draws': 0,
            'losses': 0,
            'goals_scored': 0,
            'goals_conceded': 0,
            'goal_diff': 0,
            'win_rate': 0,
            'points_per_game': 0,
            'goals_per_game': 0,
            'clean_sheets': 0
        }
    
    wins = 0
    draws = 0
    losses = 0
    goals_scored = 0
    goals_conceded = 0
    clean_sheets = 0
    
    for _, match in team_matches.iterrows():
        if match['home_team'] == team:
            goals_scored += match['home_score']
            goals_conceded += match['away_score']
            if match['away_score'] == 0:
                clean_sheets += 1
            if match['home_score'] > match['away_score']:
                wins += 1
            elif match['home_score'] < match['away_score']:
                losses += 1
            else:
                draws += 1
        else:
            goals_scored += match['away_score']
            goals_conceded += match['home_score']
            if match['home_score'] == 0:
                clean_sheets += 1
            if match['away_score'] > match['home_score']:
                wins += 1
            elif match['away_score'] < match['home_score']:
                losses += 1
            else:
                draws += 1
    
    n = len(team_matches)
    
    return {
        'matches_played': n,
        'wins': wins,
        'draws': draws,
        'losses': losses,
        'goals_scored': goals_scored,
        'goals_conceded': goals_conceded,
        'goal_diff': goals_scored - goals_conceded,
        'win_rate': wins / n if n > 0 else 0,
        'draw_rate': draws / n if n > 0 else 0,
        'loss_rate': losses / n if n > 0 else 0,
        'points_per_game': (wins * 3 + draws) / n if n > 0 else 0,
        'goals_per_game': goals_scored / n if n > 0 else 0,
        'goals_conceded_per_game': goals_conceded / n if n > 0 else 0,
        'clean_sheets': clean_sheets,
        'clean_sheet_rate': clean_sheets / n if n > 0 else 0
    }


def compute_form(df: pd.DataFrame, team: str, n_matches: int = 5) -> float:
    """
    Compute team form as a weighted average of recent results.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    team : str
        Team name
    n_matches : int
        Number of recent matches
    
    Returns
    -------
    float
        Form score (0-1, higher is better)
    """
    mask = (df['home_team'] == team) | (df['away_team'] == team)
    team_matches = df[mask].sort_values('date', ascending=False).head(n_matches)
    
    if len(team_matches) == 0:
        return 0.5  # Neutral form
    
    form_points = []
    weights = list(range(len(team_matches), 0, -1))  # More recent = higher weight
    
    for _, match in team_matches.iterrows():
        if match['home_team'] == team:
            if match['home_score'] > match['away_score']:
                form_points.append(1.0)  # Win
            elif match['home_score'] < match['away_score']:
                form_points.append(0.0)  # Loss
            else:
                form_points.append(0.5)  # Draw
        else:
            if match['away_score'] > match['home_score']:
                form_points.append(1.0)
            elif match['away_score'] < match['home_score']:
                form_points.append(0.0)
            else:
                form_points.append(0.5)
    
    # Weighted average
    return np.average(form_points, weights=weights[:len(form_points)])


def compute_can_performance(can_history: pd.DataFrame, team: str) -> Dict:
    """
    Compute CAN-specific performance features.
    
    Parameters
    ----------
    can_history : pd.DataFrame
        CAN historical data from data_scraper
    team : str
        Team name
    
    Returns
    -------
    Dict
        CAN performance features
    """
    team_row = can_history[can_history['team'] == team]
    
    if len(team_row) == 0:
        return {
            'can_titles': 0,
            'can_finals': 0,
            'can_third_places': 0,
            'can_total_podiums': 0,
            'can_experience_score': 0
        }
    
    row = team_row.iloc[0]
    
    # Calculate experience score (weighted sum)
    experience_score = (
        row['can_titles'] * 10 +
        row['can_finals'] * 5 +
        row['can_third_places'] * 3
    )
    
    return {
        'can_titles': row['can_titles'],
        'can_finals': row['can_finals'],
        'can_third_places': row['can_third_places'],
        'can_total_podiums': row['can_total_podiums'],
        'can_experience_score': experience_score
    }


def compute_shootout_features(shootouts_df: pd.DataFrame, team: str) -> Dict:
    """
    Compute penalty shootout features for a team.
    
    Parameters
    ----------
    shootouts_df : pd.DataFrame
        Shootouts data with columns: date, home_team, away_team, winner, first_shooter
    team : str
        Team name
    
    Returns
    -------
    Dict
        Shootout performance features
    """
    if shootouts_df is None or len(shootouts_df) == 0:
        return {
            'shootout_experience': 0,
            'shootout_wins': 0,
            'shootout_losses': 0,
            'shootout_win_rate': 0.5,
            'shootout_first_advantage': 0
        }
    
    # Get team's shootout matches
    mask = (shootouts_df['home_team'] == team) | (shootouts_df['away_team'] == team)
    team_shootouts = shootouts_df[mask]
    
    if len(team_shootouts) == 0:
        return {
            'shootout_experience': 0,
            'shootout_wins': 0,
            'shootout_losses': 0,
            'shootout_win_rate': 0.5,
            'shootout_first_advantage': 0
        }
    
    # Count wins/losses
    wins = (team_shootouts['winner'] == team).sum()
    total = len(team_shootouts)
    losses = total - wins
    
    # First shooter advantage
    first_shooter_matches = team_shootouts[team_shootouts['first_shooter'].notna()]
    if len(first_shooter_matches) > 0:
        shot_first_count = (first_shooter_matches['first_shooter'] == team).sum()
        shot_first_wins = ((first_shooter_matches['first_shooter'] == team) & 
                          (first_shooter_matches['winner'] == team)).sum()
        first_advantage = shot_first_wins / shot_first_count if shot_first_count > 0 else 0.5
    else:
        first_advantage = 0.5
    
    return {
        'shootout_experience': total,
        'shootout_wins': wins,
        'shootout_losses': losses,
        'shootout_win_rate': wins / total if total > 0 else 0.5,
        'shootout_first_advantage': first_advantage
    }


def compute_fifa_features(rankings: pd.DataFrame, team: str) -> Dict:
    """
    Compute FIFA ranking based features.
    
    Parameters
    ----------
    rankings : pd.DataFrame
        FIFA rankings data from data_scraper
    team : str
        Team name
    
    Returns
    -------
    Dict
        FIFA ranking features
    """
    team_row = rankings[rankings['team'] == team]
    
    if len(team_row) == 0:
        return {
            'fifa_rank': 150,  # Default for unranked
            'fifa_points': 1000,
            'fifa_rank_normalized': 0,
            'is_top_5_africa': 0,
            'is_top_10_africa': 0
        }
    
    row = team_row.iloc[0]
    
    # Normalize rank within African teams (0-1, higher is better)
    max_rank = rankings['rank'].max()
    min_rank = rankings['rank'].min()
    rank_normalized = 1 - (row['rank'] - min_rank) / (max_rank - min_rank) if max_rank > min_rank else 0.5
    
    # Determine if in top 5/10 African teams
    african_rank = rankings.reset_index(drop=True)
    african_rank['african_rank'] = range(1, len(african_rank) + 1)
    team_african_rank = african_rank[african_rank['team'] == team]['african_rank'].values
    team_african_rank = team_african_rank[0] if len(team_african_rank) > 0 else 25
    
    return {
        'fifa_rank': row['rank'],
        'fifa_points': row['points'],
        'fifa_rank_normalized': rank_normalized,
        'african_rank': team_african_rank,
        'is_top_5_africa': 1 if team_african_rank <= 5 else 0,
        'is_top_10_africa': 1 if team_african_rank <= 10 else 0
    }


def compute_team_features(
    team: str,
    match_data: pd.DataFrame,
    fifa_rankings: pd.DataFrame,
    can_history: pd.DataFrame,
    shootouts_df: pd.DataFrame = None,
    n_recent_matches: int = 10
) -> Dict:
    """
    Compute all features for a team.
    
    Parameters
    ----------
    team : str
        Team name
    match_data : pd.DataFrame
        Historical match data
    fifa_rankings : pd.DataFrame
        FIFA rankings
    can_history : pd.DataFrame
        CAN historical performance
    shootouts_df : pd.DataFrame, optional
        Penalty shootout data
    n_recent_matches : int
        Number of recent matches to consider
    
    Returns
    -------
    Dict
        All features for the team
    """
    features = {'team': team}
    
    # Recent match statistics
    match_stats = compute_team_stats(match_data, team, n_recent_matches)
    features.update(match_stats)
    
    # Form (last 5 matches)
    features['form_5'] = compute_form(match_data, team, 5)
    features['form_10'] = compute_form(match_data, team, 10)
    
    # FIFA ranking features
    fifa_features = compute_fifa_features(fifa_rankings, team)
    features.update(fifa_features)
    
    # CAN history features
    can_features = compute_can_performance(can_history, team)
    features.update(can_features)
    
    # Shootout features (important for knockout stages)
    shootout_features = compute_shootout_features(shootouts_df, team)
    features.update(shootout_features)
    
    return features


def create_team_feature_matrix(
    teams: List[str],
    match_data: pd.DataFrame,
    fifa_rankings: pd.DataFrame,
    can_history: pd.DataFrame,
    shootouts_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Create feature matrix for all teams.
    
    Parameters
    ----------
    teams : List[str]
        List of team names
    match_data : pd.DataFrame
        Historical match data
    fifa_rankings : pd.DataFrame
        FIFA rankings
    can_history : pd.DataFrame
        CAN historical performance
    shootouts_df : pd.DataFrame, optional
        Penalty shootout data
    
    Returns
    -------
    pd.DataFrame
        Feature matrix with one row per team
    """
    all_features = []
    
    for team in teams:
        features = compute_team_features(
            team, 
            match_data, 
            fifa_rankings, 
            can_history,
            shootouts_df
        )
        all_features.append(features)
    
    df = pd.DataFrame(all_features)
    
    # Handle NaN values - fill with appropriate defaults
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    
    return df


def normalize_features(df: pd.DataFrame, exclude_cols: List[str] = None) -> pd.DataFrame:
    """
    Normalize numerical features to 0-1 range.
    
    Parameters
    ----------
    df : pd.DataFrame
        Feature matrix
    exclude_cols : List[str]
        Columns to exclude from normalization
    
    Returns
    -------
    pd.DataFrame
        Normalized feature matrix
    """
    if exclude_cols is None:
        exclude_cols = ['team']
    
    df = df.copy()
    
    for col in df.columns:
        if col not in exclude_cols and df[col].dtype in ['int64', 'float64']:
            min_val = df[col].min()
            max_val = df[col].max()
            if max_val > min_val:
                df[col] = (df[col] - min_val) / (max_val - min_val)
    
    return df


if __name__ == "__main__":
    # Test feature engineering
    from data_scraper import (
        load_international_results, 
        filter_african_matches,
        get_fifa_rankings, 
        get_can_historical_data,
        CAN_TEAMS
    )
    from preprocessing import prepare_for_modeling
    
    print("Loading and preprocessing data...")
    results = load_international_results()
    african_results = filter_african_matches(results)
    processed = prepare_for_modeling(african_results)
    
    fifa_rankings = get_fifa_rankings()
    can_history = get_can_historical_data()
    
    print("\nCreating feature matrix for CAN teams...")
    feature_matrix = create_team_feature_matrix(
        CAN_TEAMS,
        processed,
        fifa_rankings,
        can_history
    )
    
    print(f"\nFeature matrix shape: {feature_matrix.shape}")
    print(f"\nColumns: {list(feature_matrix.columns)}")
    print(f"\nTop teams by FIFA rank:")
    print(feature_matrix.sort_values('fifa_rank').head(10)[['team', 'fifa_rank', 'win_rate', 'can_titles']])
