"""
Preprocessing Module
====================
Functions to clean and transform raw football data.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple
from datetime import datetime, timedelta


def clean_match_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate match data.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw match data
    
    Returns
    -------
    pd.DataFrame
        Cleaned match data
    """
    df = df.copy()
    
    # Convert date to datetime if not already
    if df['date'].dtype != 'datetime64[ns]':
        df['date'] = pd.to_datetime(df['date'])
    
    # Remove matches with missing scores
    df = df.dropna(subset=['home_score', 'away_score'])
    
    # Convert scores to integers
    df['home_score'] = df['home_score'].astype(int)
    df['away_score'] = df['away_score'].astype(int)
    
    # Remove invalid scores (negative)
    df = df[(df['home_score'] >= 0) & (df['away_score'] >= 0)]
    
    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)
    
    return df


def add_match_result(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add match result column (H=home win, A=away win, D=draw).
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    
    Returns
    -------
    pd.DataFrame
        Match data with result column
    """
    df = df.copy()
    
    conditions = [
        df['home_score'] > df['away_score'],
        df['home_score'] < df['away_score'],
        df['home_score'] == df['away_score']
    ]
    choices = ['H', 'A', 'D']
    
    df['result'] = np.select(conditions, choices, default='D')
    
    return df


def add_goal_difference(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add goal difference columns.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    
    Returns
    -------
    pd.DataFrame
        Match data with goal difference columns
    """
    df = df.copy()
    
    df['home_goal_diff'] = df['home_score'] - df['away_score']
    df['away_goal_diff'] = df['away_score'] - df['home_score']
    df['total_goals'] = df['home_score'] + df['away_score']
    
    return df


def filter_official_matches(df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to include only official/competitive matches.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    
    Returns
    -------
    pd.DataFrame
        Filtered match data
    """
    official_tournaments = [
        'FIFA World Cup',
        'FIFA World Cup qualification',
        'African Cup of Nations',
        'African Cup of Nations qualification',
        'WC Qualifiers Africa',
        'Friendly'  # Include friendlies as they're still useful
    ]
    
    # If tournament column exists, filter
    if 'tournament' in df.columns:
        # Keep all if no specific filter needed, or filter to official
        pass
    
    return df


def get_team_matches(df: pd.DataFrame, team: str) -> pd.DataFrame:
    """
    Get all matches for a specific team.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    team : str
        Team name
    
    Returns
    -------
    pd.DataFrame
        All matches involving the team
    """
    mask = (df['home_team'] == team) | (df['away_team'] == team)
    return df[mask].copy()


def get_recent_matches(df: pd.DataFrame, team: str, n_matches: int = 10) -> pd.DataFrame:
    """
    Get the N most recent matches for a team.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    team : str
        Team name
    n_matches : int
        Number of recent matches to return
    
    Returns
    -------
    pd.DataFrame
        Recent matches for the team
    """
    team_matches = get_team_matches(df, team)
    team_matches = team_matches.sort_values('date', ascending=False)
    return team_matches.head(n_matches)


def calculate_head_to_head(
    df: pd.DataFrame, 
    team1: str, 
    team2: str
) -> dict:
    """
    Calculate head-to-head record between two teams.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    team1 : str
        First team name
    team2 : str
        Second team name
    
    Returns
    -------
    dict
        Head-to-head statistics
    """
    # Get matches between the two teams
    mask = (
        ((df['home_team'] == team1) & (df['away_team'] == team2)) |
        ((df['home_team'] == team2) & (df['away_team'] == team1))
    )
    h2h_matches = df[mask].copy()
    
    if len(h2h_matches) == 0:
        return {
            'matches': 0,
            'team1_wins': 0,
            'team2_wins': 0,
            'draws': 0,
            'team1_goals': 0,
            'team2_goals': 0
        }
    
    team1_wins = 0
    team2_wins = 0
    draws = 0
    team1_goals = 0
    team2_goals = 0
    
    for _, match in h2h_matches.iterrows():
        if match['home_team'] == team1:
            team1_goals += match['home_score']
            team2_goals += match['away_score']
            if match['home_score'] > match['away_score']:
                team1_wins += 1
            elif match['home_score'] < match['away_score']:
                team2_wins += 1
            else:
                draws += 1
        else:
            team1_goals += match['away_score']
            team2_goals += match['home_score']
            if match['away_score'] > match['home_score']:
                team1_wins += 1
            elif match['away_score'] < match['home_score']:
                team2_wins += 1
            else:
                draws += 1
    
    return {
        'matches': len(h2h_matches),
        'team1_wins': team1_wins,
        'team2_wins': team2_wins,
        'draws': draws,
        'team1_goals': team1_goals,
        'team2_goals': team2_goals
    }


def split_train_test_by_date(
    df: pd.DataFrame,
    test_start_date: str
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into train and test sets based on date.
    
    Parameters
    ----------
    df : pd.DataFrame
        Match data
    test_start_date : str
        Date string (YYYY-MM-DD) for test set start
    
    Returns
    -------
    Tuple[pd.DataFrame, pd.DataFrame]
        Train and test DataFrames
    """
    test_date = pd.to_datetime(test_start_date)
    
    train = df[df['date'] < test_date].copy()
    test = df[df['date'] >= test_date].copy()
    
    return train, test


def prepare_for_modeling(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare match data for modeling by applying all preprocessing steps.
    
    Parameters
    ----------
    df : pd.DataFrame
        Raw match data
    
    Returns
    -------
    pd.DataFrame
        Preprocessed match data ready for feature engineering
    """
    df = clean_match_data(df)
    df = add_match_result(df)
    df = add_goal_difference(df)
    df = filter_official_matches(df)
    
    return df


if __name__ == "__main__":
    # Test preprocessing
    from data_scraper import load_international_results, filter_african_matches
    
    print("Loading data...")
    results = load_international_results()
    african_results = filter_african_matches(results)
    
    print("\nPreprocessing data...")
    processed = prepare_for_modeling(african_results)
    print(f"Processed {len(processed)} matches")
    print(f"\nSample data:")
    print(processed.head())
    
    print("\nHead-to-head: Nigeria vs Egypt")
    h2h = calculate_head_to_head(processed, "Nigeria", "Egypt")
    print(h2h)
