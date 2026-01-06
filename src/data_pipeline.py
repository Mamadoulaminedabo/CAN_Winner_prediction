"""
Data Pipeline Module
=====================
Complete pipeline for:
1. Extracting African teams from CAN matches
2. Normalizing team names using historical mappings
3. Cleaning dates and handling missing values
"""

import pandas as pd
import numpy as np
import os
from typing import Dict, List, Tuple
from datetime import datetime

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


def load_former_names() -> pd.DataFrame:
    """
    Load historical team name mappings.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with current, former, start_date, end_date columns
    """
    filepath = os.path.join(RAW_DIR, "former_names.csv")
    df = pd.read_csv(filepath)
    df['start_date'] = pd.to_datetime(df['start_date'])
    df['end_date'] = pd.to_datetime(df['end_date'])
    return df


def create_name_mapping() -> Dict[str, str]:
    """
    Create a mapping of former names to current names.
    
    Also includes common variations and special cases for African teams.
    
    Returns
    -------
    Dict[str, str]
        Mapping from old/variant name to current official name
    """
    # Load mappings from CSV
    former_names = load_former_names()
    
    # Create base mapping from CSV
    mapping = {}
    for _, row in former_names.iterrows():
        mapping[row['former']] = row['current']
    
    # Add additional African team name variations
    additional_mappings = {
        # Common variations
        "Côte d'Ivoire": "Ivory Coast",
        "Cote d'Ivoire": "Ivory Coast",
        "Cote d'Ivoire": "Ivory Coast",
        "Cote dIvoire": "Ivory Coast",
        
        # DR Congo variations
        "Congo DR": "DR Congo",
        "Democratic Republic of Congo": "DR Congo",
        "Dem. Rep. of the Congo": "DR Congo",
        "DRC": "DR Congo",
        "Zaire": "DR Congo",
        "Zaïre": "DR Congo",
        "Congo-Kinshasa": "DR Congo",
        "Congo-Léopoldville": "DR Congo",
        
        # Republic of Congo (different from DR Congo)
        "Congo-Brazzaville": "Congo",
        "Republic of the Congo": "Congo",
        
        # Cape Verde
        "Cabo Verde": "Cape Verde",
        
        # Eswatini/Swaziland (already in CSV but ensure)
        "Swaziland": "Eswatini",
        
        # Other variations
        "Gambia": "Gambia",
        "The Gambia": "Gambia",
        
        # North African
        "Lybia": "Libya",
        
        # Historical names
        "Gold Coast": "Ghana",
        "Dahomey": "Benin",
        "Upper Volta": "Burkina Faso",
        "Nyasaland": "Malawi",
        "Northern Rhodesia": "Zambia",
        "Southern Rhodesia": "Zimbabwe",
        "Tanganyika": "Tanzania",
        "Belgian Congo": "DR Congo",
        "French Somaliland": "Djibouti",
        "Portuguese Guinea": "Guinea-Bissau",
    }
    
    mapping.update(additional_mappings)
    
    return mapping


def normalize_team_name(name: str, mapping: Dict[str, str]) -> str:
    """
    Normalize a team name using the mapping.
    
    Parameters
    ----------
    name : str
        Team name to normalize
    mapping : Dict[str, str]
        Name mapping dictionary
    
    Returns
    -------
    str
        Normalized team name
    """
    if pd.isna(name):
        return name
    
    # Check direct mapping
    if name in mapping:
        return mapping[name]
    
    # Try case-insensitive match
    name_lower = name.lower()
    for old_name, new_name in mapping.items():
        if old_name.lower() == name_lower:
            return new_name
    
    return name


def extract_african_teams_from_can(results_df: pd.DataFrame) -> List[str]:
    """
    Extract all African teams that have participated in CAN.
    
    Parameters
    ----------
    results_df : pd.DataFrame
        Full results dataset
    
    Returns
    -------
    List[str]
        List of unique African team names from CAN
    """
    can_matches = results_df[results_df['tournament'] == 'African Cup of Nations']
    
    home_teams = can_matches['home_team'].unique()
    away_teams = can_matches['away_team'].unique()
    
    all_teams = set(home_teams) | set(away_teams)
    
    return sorted(list(all_teams))


def filter_african_matches(df: pd.DataFrame, african_teams: List[str]) -> pd.DataFrame:
    """
    Filter matches to include only those with African teams.
    
    Parameters
    ----------
    df : pd.DataFrame
        Full match dataset
    african_teams : List[str]
        List of African team names
    
    Returns
    -------
    pd.DataFrame
        Filtered dataset
    """
    mask = (df['home_team'].isin(african_teams)) | (df['away_team'].isin(african_teams))
    return df[mask].copy()


def clean_dates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and validate date column.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset with 'date' column
    
    Returns
    -------
    pd.DataFrame
        Cleaned dataset
    """
    df = df.copy()
    
    # Convert to datetime
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    
    # Remove rows with invalid dates
    invalid_dates = df['date'].isna().sum()
    if invalid_dates > 0:
        print(f"Warning: Removed {invalid_dates} rows with invalid dates")
        df = df.dropna(subset=['date'])
    
    # Sort by date
    df = df.sort_values('date').reset_index(drop=True)
    
    # Add useful date columns
    df['year'] = df['date'].dt.year
    df['month'] = df['date'].dt.month
    df['day_of_week'] = df['date'].dt.day_name()
    
    return df


def handle_missing_values(df: pd.DataFrame, dataset_type: str = 'results') -> pd.DataFrame:
    """
    Handle missing values based on dataset type.
    
    Strategy:
    - Scores: Remove rows with missing scores (essential data)
    - City/Country: Fill with 'Unknown'
    - Neutral: Fill with False
    - Minute (goalscorers): Fill with median or remove
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset to clean
    dataset_type : str
        Type of dataset ('results', 'goalscorers', 'shootouts')
    
    Returns
    -------
    pd.DataFrame
        Cleaned dataset
    """
    df = df.copy()
    
    if dataset_type == 'results':
        # Remove rows with missing scores (essential)
        before_count = len(df)
        df = df.dropna(subset=['home_score', 'away_score'])
        after_count = len(df)
        if before_count > after_count:
            print(f"Removed {before_count - after_count} rows with missing scores")
        
        # Fill city and country with 'Unknown'
        if 'city' in df.columns:
            df['city'] = df['city'].fillna('Unknown')
        if 'country' in df.columns:
            df['country'] = df['country'].fillna('Unknown')
        
        # Fill neutral with False
        if 'neutral' in df.columns:
            df['neutral'] = df['neutral'].fillna(False)
            # Convert to boolean if needed
            if df['neutral'].dtype == object:
                df['neutral'] = df['neutral'].apply(
                    lambda x: True if str(x).upper() == 'TRUE' else False
                )
        
        # Ensure scores are integers
        df['home_score'] = df['home_score'].astype(int)
        df['away_score'] = df['away_score'].astype(int)
    
    elif dataset_type == 'goalscorers':
        # Remove rows with missing scorer (essential)
        df = df.dropna(subset=['scorer'])
        
        # Fill missing minutes with median
        if 'minute' in df.columns:
            median_minute = df['minute'].median()
            df['minute'] = df['minute'].fillna(median_minute)
            df['minute'] = df['minute'].astype(int)
        
        # Fill boolean columns with False
        for col in ['own_goal', 'penalty']:
            if col in df.columns:
                df[col] = df[col].fillna(False)
                if df[col].dtype == object:
                    df[col] = df[col].apply(
                        lambda x: True if str(x).upper() == 'TRUE' else False
                    )
    
    elif dataset_type == 'shootouts':
        # Remove rows with missing winner
        df = df.dropna(subset=['winner'])
        
        # Fill first_shooter with 'Unknown'
        if 'first_shooter' in df.columns:
            df['first_shooter'] = df['first_shooter'].fillna('Unknown')
    
    return df


def normalize_all_team_names(df: pd.DataFrame, mapping: Dict[str, str]) -> pd.DataFrame:
    """
    Normalize team names in all team columns of a DataFrame.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset with team columns
    mapping : Dict[str, str]
        Name mapping dictionary
    
    Returns
    -------
    pd.DataFrame
        Dataset with normalized team names
    """
    df = df.copy()
    
    team_columns = ['home_team', 'away_team', 'team', 'winner', 'first_shooter']
    
    for col in team_columns:
        if col in df.columns:
            df[col] = df[col].apply(lambda x: normalize_team_name(x, mapping))
    
    return df


def create_african_teams_dataset(since_year: int = 2010) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Main pipeline function to create cleaned African football datasets.
    
    Parameters
    ----------
    since_year : int
        Filter matches from this year onwards
    
    Returns
    -------
    Tuple of DataFrames
        african_results, african_goalscorers, african_shootouts, african_teams
    """
    print("="*60)
    print("      AFRICAN FOOTBALL DATA PIPELINE")
    print("="*60)
    
    # Create name mapping
    print("\n1. Loading name mappings...")
    name_mapping = create_name_mapping()
    print(f"   Created {len(name_mapping)} name mappings")
    
    # Load results and extract African teams from CAN
    print("\n2. Loading results and extracting African teams...")
    results_path = os.path.join(RAW_DIR, "results.csv")
    all_results = pd.read_csv(results_path)
    print(f"   Total matches loaded: {len(all_results)}")
    
    # First normalize names, then extract CAN teams
    all_results = normalize_all_team_names(all_results, name_mapping)
    african_teams = extract_african_teams_from_can(all_results)
    print(f"   Found {len(african_teams)} African teams from CAN")
    
    # Filter to African matches
    print("\n3. Filtering African matches...")
    african_results = filter_african_matches(all_results, african_teams)
    print(f"   African matches (all time): {len(african_results)}")
    
    # Filter by year
    african_results['date'] = pd.to_datetime(african_results['date'])
    african_results = african_results[african_results['date'].dt.year >= since_year]
    print(f"   African matches (since {since_year}): {len(african_results)}")
    
    # Clean dates and handle missing values
    print("\n4. Cleaning results data...")
    african_results = clean_dates(african_results)
    african_results = handle_missing_values(african_results, 'results')
    
    # Add computed columns
    african_results['total_goals'] = african_results['home_score'] + african_results['away_score']
    african_results['goal_diff'] = african_results['home_score'] - african_results['away_score']
    african_results['result'] = african_results.apply(
        lambda x: 'H' if x['home_score'] > x['away_score'] 
        else ('A' if x['home_score'] < x['away_score'] else 'D'), axis=1
    )
    
    # Process goalscorers
    print("\n5. Processing goalscorers data...")
    goalscorers_path = os.path.join(RAW_DIR, "goalscorers.csv")
    all_goalscorers = pd.read_csv(goalscorers_path)
    all_goalscorers = normalize_all_team_names(all_goalscorers, name_mapping)
    
    african_goalscorers = filter_african_matches(all_goalscorers, african_teams)
    african_goalscorers['date'] = pd.to_datetime(african_goalscorers['date'])
    african_goalscorers = african_goalscorers[african_goalscorers['date'].dt.year >= since_year]
    african_goalscorers = handle_missing_values(african_goalscorers, 'goalscorers')
    print(f"   African goals (since {since_year}): {len(african_goalscorers)}")
    
    # Process shootouts
    print("\n6. Processing shootouts data...")
    shootouts_path = os.path.join(RAW_DIR, "shootouts.csv")
    all_shootouts = pd.read_csv(shootouts_path)
    all_shootouts = normalize_all_team_names(all_shootouts, name_mapping)
    
    african_shootouts = filter_african_matches(all_shootouts, african_teams)
    african_shootouts['date'] = pd.to_datetime(african_shootouts['date'])
    african_shootouts = african_shootouts[african_shootouts['date'].dt.year >= since_year]
    african_shootouts = handle_missing_values(african_shootouts, 'shootouts')
    print(f"   African shootouts (since {since_year}): {len(african_shootouts)}")
    
    # Create teams summary
    print("\n7. Creating teams summary...")
    teams_summary = create_teams_summary(african_results, african_teams)
    
    # Save processed datasets
    print("\n8. Saving processed datasets...")
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    
    african_results.to_csv(os.path.join(PROCESSED_DIR, 'african_results.csv'), index=False)
    african_goalscorers.to_csv(os.path.join(PROCESSED_DIR, 'african_goalscorers.csv'), index=False)
    african_shootouts.to_csv(os.path.join(PROCESSED_DIR, 'african_shootouts.csv'), index=False)
    teams_summary.to_csv(os.path.join(PROCESSED_DIR, 'african_teams.csv'), index=False)
    
    print(f"   Saved to {PROCESSED_DIR}")
    
    print("\n" + "="*60)
    print("      PIPELINE COMPLETE")
    print("="*60)
    print(f"\nOutput files:")
    print(f"  - african_results.csv: {len(african_results)} matches")
    print(f"  - african_goalscorers.csv: {len(african_goalscorers)} goals")
    print(f"  - african_shootouts.csv: {len(african_shootouts)} shootouts")
    print(f"  - african_teams.csv: {len(teams_summary)} teams")
    
    return african_results, african_goalscorers, african_shootouts, teams_summary


def create_teams_summary(results_df: pd.DataFrame, teams: List[str]) -> pd.DataFrame:
    """
    Create a summary dataset for each African team.
    
    Parameters
    ----------
    results_df : pd.DataFrame
        African results dataset
    teams : List[str]
        List of African teams
    
    Returns
    -------
    pd.DataFrame
        Team summary with statistics
    """
    summaries = []
    
    for team in teams:
        # Get team matches
        home_matches = results_df[results_df['home_team'] == team]
        away_matches = results_df[results_df['away_team'] == team]
        
        total_matches = len(home_matches) + len(away_matches)
        
        if total_matches == 0:
            continue
        
        # Calculate wins, draws, losses
        home_wins = len(home_matches[home_matches['result'] == 'H'])
        home_draws = len(home_matches[home_matches['result'] == 'D'])
        home_losses = len(home_matches[home_matches['result'] == 'A'])
        
        away_wins = len(away_matches[away_matches['result'] == 'A'])
        away_draws = len(away_matches[away_matches['result'] == 'D'])
        away_losses = len(away_matches[away_matches['result'] == 'H'])
        
        total_wins = home_wins + away_wins
        total_draws = home_draws + away_draws
        total_losses = home_losses + away_losses
        
        # Goals
        home_scored = home_matches['home_score'].sum()
        home_conceded = home_matches['away_score'].sum()
        away_scored = away_matches['away_score'].sum()
        away_conceded = away_matches['home_score'].sum()
        
        total_scored = home_scored + away_scored
        total_conceded = home_conceded + away_conceded
        
        # CAN specific
        can_matches = len(results_df[
            (results_df['tournament'] == 'African Cup of Nations') &
            ((results_df['home_team'] == team) | (results_df['away_team'] == team))
        ])
        
        summaries.append({
            'team': team,
            'total_matches': total_matches,
            'wins': total_wins,
            'draws': total_draws,
            'losses': total_losses,
            'goals_scored': total_scored,
            'goals_conceded': total_conceded,
            'goal_difference': total_scored - total_conceded,
            'win_rate': total_wins / total_matches if total_matches > 0 else 0,
            'points_per_game': (total_wins * 3 + total_draws) / total_matches if total_matches > 0 else 0,
            'can_matches': can_matches
        })
    
    return pd.DataFrame(summaries).sort_values('win_rate', ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    # Run the pipeline
    results, goalscorers, shootouts, teams = create_african_teams_dataset(since_year=2010)
    
    print("\n\nTOP 15 AFRICAN TEAMS BY WIN RATE:")
    print(teams[['team', 'total_matches', 'wins', 'win_rate', 'can_matches']].head(15).to_string(index=False))
