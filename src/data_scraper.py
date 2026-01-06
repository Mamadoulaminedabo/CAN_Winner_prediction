"""
Data Scraper Module
====================
Functions to collect and load football data from various sources.

Sources:
- GitHub: International Football Results (1872-2025)
  https://github.com/Mamadoulaminedabo/international_results
- FIFA Rankings: Historical team rankings
- CAN Results: Historical tournament data
"""

import os
import pandas as pd
import requests
from typing import Optional, Dict, List
from datetime import datetime
import json

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
EXTERNAL_DIR = os.path.join(DATA_DIR, "external")

# GitHub repository for data
GITHUB_DATA_URL = "https://raw.githubusercontent.com/Mamadoulaminedabo/international_results/main"

# Data files to download
DATA_FILES = [
    "results.csv",
    "goalscorers.csv", 
    "shootouts.csv",
]


def download_data_from_github(force: bool = False) -> bool:
    """
    Download football data from GitHub repository.
    
    Parameters
    ----------
    force : bool
        If True, download even if files exist
        
    Returns
    -------
    bool
        True if download successful
    """
    os.makedirs(RAW_DIR, exist_ok=True)
    
    all_success = True
    
    for filename in DATA_FILES:
        filepath = os.path.join(RAW_DIR, filename)
        
        if os.path.exists(filepath) and not force:
            continue
            
        url = f"{GITHUB_DATA_URL}/{filename}"
        print(f"Downloading {filename} from GitHub...")
        
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            
            with open(filepath, 'wb') as f:
                f.write(response.content)
            
            print(f"   {filename} downloaded ({len(response.content) / 1024 / 1024:.1f} MB)")
            
        except requests.RequestException as e:
            print(f"   Failed to download {filename}: {e}")
            all_success = False
    
    return all_success


def ensure_data_available() -> bool:
    """Check if data is available, download if not."""
    results_path = os.path.join(RAW_DIR, "results.csv")
    
    if not os.path.exists(results_path):
        print("Warning: Data not found locally. Downloading from GitHub...")
        return download_data_from_github()
    
    return True

# Import CAN 2025 teams from dedicated module
try:
    from .can_2025_teams import CAN_2025_TEAMS
    CAN_TEAMS = CAN_2025_TEAMS
except ImportError:
    # Fallback if import fails
    CAN_TEAMS = [
        "South Africa", "Algeria", "Benin", "Botswana", "Burkina Faso",
        "Cameroon", "Comoros", "Ivory Coast", "Egypt", "Gabon",
        "Guinea", "Equatorial Guinea", "Liberia", "Mali", "Morocco",
        "Mauritania", "Mozambique", "Nigeria", "DR Congo", "Senegal",
        "Sudan", "South Sudan", "Tanzania", "Tunisia", "Uganda",
        "Zambia", "Zimbabwe"
    ]

# Team name mappings for standardization
TEAM_NAME_MAPPINGS = {
    "Côte d'Ivoire": "Ivory Coast",
    "Cote d'Ivoire": "Ivory Coast",
    "Congo DR": "DR Congo",
    "Democratic Republic of Congo": "DR Congo",
    "Dem. Rep. of the Congo": "DR Congo",
    "Congo": "Congo",
    "Republic of Congo": "Congo",
    "Cabo Verde": "Cape Verde",
    "Eswatini": "Swaziland",
}

# Historical CAN results
CAN_HISTORY = {
    2023: {"winner": "Ivory Coast", "runner_up": "Nigeria", "third": "South Africa", "host": "Ivory Coast"},
    2021: {"winner": "Senegal", "runner_up": "Egypt", "third": "Cameroon", "host": "Cameroon"},
    2019: {"winner": "Algeria", "runner_up": "Senegal", "third": "Nigeria", "host": "Egypt"},
    2017: {"winner": "Cameroon", "runner_up": "Egypt", "third": "Burkina Faso", "host": "Gabon"},
    2015: {"winner": "Ivory Coast", "runner_up": "Ghana", "third": "DR Congo", "host": "Equatorial Guinea"},
    2013: {"winner": "Nigeria", "runner_up": "Burkina Faso", "third": "Mali", "host": "South Africa"},
    2012: {"winner": "Zambia", "runner_up": "Ivory Coast", "third": "Mali", "host": "Gabon"},
    2010: {"winner": "Egypt", "runner_up": "Ghana", "third": "Nigeria", "host": "Angola"},
}


def load_international_results(filepath: Optional[str] = None) -> pd.DataFrame:
    """
    Load international football results dataset.
    
    Parameters
    ----------
    filepath : str, optional
        Path to the CSV file. If None, uses default path.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with columns: date, home_team, away_team, home_score, 
        away_score, tournament, city, country, neutral
    """
    if filepath is None:
        filepath = os.path.join(RAW_DIR, "results.csv")
    
    if not os.path.exists(filepath):
        print(f"Warning: Data file not found at {filepath}")
        print("Please download the Kaggle dataset: 'International Football Results'")
        print("and place results.csv in data/raw/")
        return create_sample_data()
    
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    
    return df


def create_sample_data() -> pd.DataFrame:
    """
    Create sample international football data for development/testing.
    
    Returns
    -------
    pd.DataFrame
        Sample dataset with recent African football matches
    """
    matches = [
        # CAN 2023 matches
        {"date": "2024-01-13", "home_team": "Ivory Coast", "away_team": "Guinea-Bissau", "home_score": 2, "away_score": 0, "tournament": "African Cup of Nations"},
        {"date": "2024-01-18", "home_team": "Nigeria", "away_team": "Ivory Coast", "home_score": 1, "away_score": 0, "tournament": "African Cup of Nations"},
        {"date": "2024-01-21", "home_team": "Equatorial Guinea", "away_team": "Ivory Coast", "home_score": 4, "away_score": 0, "tournament": "African Cup of Nations"},
        {"date": "2024-01-28", "home_team": "Senegal", "away_team": "Ivory Coast", "home_score": 1, "away_score": 1, "tournament": "African Cup of Nations"},
        {"date": "2024-02-07", "home_team": "DR Congo", "away_team": "Ivory Coast", "home_score": 1, "away_score": 2, "tournament": "African Cup of Nations"},
        {"date": "2024-02-11", "home_team": "Ivory Coast", "away_team": "Nigeria", "home_score": 2, "away_score": 1, "tournament": "African Cup of Nations"},
        
        # CAN 2021 matches
        {"date": "2022-02-06", "home_team": "Senegal", "away_team": "Egypt", "home_score": 0, "away_score": 0, "tournament": "African Cup of Nations"},
        {"date": "2022-02-03", "home_team": "Senegal", "away_team": "Burkina Faso", "home_score": 3, "away_score": 1, "tournament": "African Cup of Nations"},
        {"date": "2022-02-02", "home_team": "Cameroon", "away_team": "Egypt", "home_score": 0, "away_score": 0, "tournament": "African Cup of Nations"},
        
        # CAN 2019 matches
        {"date": "2019-07-19", "home_team": "Algeria", "away_team": "Senegal", "home_score": 1, "away_score": 0, "tournament": "African Cup of Nations"},
        {"date": "2019-07-14", "home_team": "Algeria", "away_team": "Nigeria", "home_score": 2, "away_score": 1, "tournament": "African Cup of Nations"},
        
        # Recent friendlies and qualifiers
        {"date": "2024-06-05", "home_team": "Nigeria", "away_team": "South Africa", "home_score": 2, "away_score": 1, "tournament": "Friendly"},
        {"date": "2024-06-09", "home_team": "Morocco", "away_team": "Zambia", "home_score": 3, "away_score": 0, "tournament": "Friendly"},
        {"date": "2024-09-07", "home_team": "Egypt", "away_team": "Cape Verde", "home_score": 2, "away_score": 2, "tournament": "WC Qualifiers Africa"},
        {"date": "2024-09-10", "home_team": "Senegal", "away_team": "Malawi", "home_score": 4, "away_score": 0, "tournament": "WC Qualifiers Africa"},
        {"date": "2024-10-12", "home_team": "Algeria", "away_team": "Togo", "home_score": 5, "away_score": 1, "tournament": "WC Qualifiers Africa"},
        {"date": "2024-10-15", "home_team": "Cameroon", "away_team": "Kenya", "home_score": 1, "away_score": 0, "tournament": "WC Qualifiers Africa"},
        {"date": "2024-11-14", "home_team": "Ghana", "away_team": "Angola", "home_score": 1, "away_score": 1, "tournament": "WC Qualifiers Africa"},
        {"date": "2024-11-18", "home_team": "Mali", "away_team": "Eswatini", "home_score": 3, "away_score": 0, "tournament": "WC Qualifiers Africa"},
        
        # More historical data for better training
        {"date": "2023-06-17", "home_team": "Morocco", "away_team": "Brazil", "home_score": 2, "away_score": 1, "tournament": "Friendly"},
        {"date": "2023-09-09", "home_team": "Nigeria", "away_team": "Benin", "home_score": 2, "away_score": 0, "tournament": "Friendly"},
        {"date": "2023-09-12", "home_team": "Senegal", "away_team": "Rwanda", "home_score": 3, "away_score": 0, "tournament": "WC Qualifiers Africa"},
        {"date": "2023-10-13", "home_team": "Egypt", "away_team": "Djibouti", "home_score": 6, "away_score": 0, "tournament": "WC Qualifiers Africa"},
        {"date": "2023-10-17", "home_team": "Tunisia", "away_team": "Namibia", "home_score": 2, "away_score": 0, "tournament": "WC Qualifiers Africa"},
        {"date": "2023-11-16", "home_team": "Ivory Coast", "away_team": "Burundi", "home_score": 4, "away_score": 0, "tournament": "Friendly"},
        {"date": "2023-11-20", "home_team": "Algeria", "away_team": "Bolivia", "home_score": 3, "away_score": 2, "tournament": "Friendly"},
        
        # World Cup 2022 African games
        {"date": "2022-11-21", "home_team": "Senegal", "away_team": "Netherlands", "home_score": 0, "away_score": 2, "tournament": "FIFA World Cup"},
        {"date": "2022-11-22", "home_team": "Morocco", "away_team": "Croatia", "home_score": 0, "away_score": 0, "tournament": "FIFA World Cup"},
        {"date": "2022-11-22", "home_team": "Tunisia", "away_team": "Denmark", "home_score": 0, "away_score": 0, "tournament": "FIFA World Cup"},
        {"date": "2022-11-24", "home_team": "Cameroon", "away_team": "Switzerland", "home_score": 0, "away_score": 1, "tournament": "FIFA World Cup"},
        {"date": "2022-11-24", "home_team": "Ghana", "away_team": "Portugal", "home_score": 2, "away_score": 3, "tournament": "FIFA World Cup"},
        {"date": "2022-11-28", "home_team": "Cameroon", "away_team": "Serbia", "home_score": 3, "away_score": 3, "tournament": "FIFA World Cup"},
        {"date": "2022-12-01", "home_team": "Morocco", "away_team": "Canada", "home_score": 2, "away_score": 1, "tournament": "FIFA World Cup"},
        {"date": "2022-12-06", "home_team": "Morocco", "away_team": "Spain", "home_score": 0, "away_score": 0, "tournament": "FIFA World Cup"},
        {"date": "2022-12-10", "home_team": "Morocco", "away_team": "Portugal", "home_score": 1, "away_score": 0, "tournament": "FIFA World Cup"},
        {"date": "2022-12-14", "home_team": "France", "away_team": "Morocco", "home_score": 2, "away_score": 0, "tournament": "FIFA World Cup"},
    ]
    
    df = pd.DataFrame(matches)
    df['date'] = pd.to_datetime(df['date'])
    df['city'] = 'Unknown'
    df['country'] = 'Unknown'
    df['neutral'] = False
    
    return df


def filter_african_matches(df: pd.DataFrame, since_year: int = 2010) -> pd.DataFrame:
    """
    Filter dataset to include only African teams' matches since a given year.
    
    Parameters
    ----------
    df : pd.DataFrame
        Full international results dataset
    since_year : int
        Start year for filtering
    
    Returns
    -------
    pd.DataFrame
        Filtered dataset with African team matches
    """
    # List of African countries
    african_countries = [
        "Algeria", "Morocco", "Tunisia", "Egypt", "Senegal", "Cameroon",
        "Nigeria", "Ivory Coast", "Ghana", "Mali", "Guinea", "Burkina Faso",
        "DR Congo", "South Africa", "Cape Verde", "Equatorial Guinea",
        "Gabon", "Zimbabwe", "Mozambique", "Uganda", "Tanzania", "Sudan",
        "Comoros", "Mauritania", "Zambia", "Angola", "Libya", "Ethiopia",
        "Kenya", "Togo", "Benin", "Rwanda", "Madagascar", "Niger",
        "Central African Republic", "Malawi", "Namibia", "Botswana",
        "Lesotho", "Eswatini", "Sierra Leone", "Liberia", "Gambia",
        "Guinea-Bissau", "Mauritius", "Seychelles", "São Tomé and Príncipe",
        "Chad", "Djibouti", "Eritrea", "Somalia", "South Sudan", "Burundi"
    ]
    
    # Standardize team names first
    df = standardize_team_names(df)
    
    # Filter by year
    df = df[df['date'].dt.year >= since_year].copy()
    
    # Filter to include matches where at least one team is African
    mask = df['home_team'].isin(african_countries) | df['away_team'].isin(african_countries)
    
    return df[mask].reset_index(drop=True)


def standardize_team_names(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize team names across the dataset.
    
    Parameters
    ----------
    df : pd.DataFrame
        Dataset with team names
    
    Returns
    -------
    pd.DataFrame
        Dataset with standardized team names
    """
    df = df.copy()
    for old_name, new_name in TEAM_NAME_MAPPINGS.items():
        df['home_team'] = df['home_team'].replace(old_name, new_name)
        df['away_team'] = df['away_team'].replace(old_name, new_name)
    
    return df


def get_fifa_rankings(cutoff_date: Optional[pd.Timestamp] = None) -> pd.DataFrame:
    """
    Get FIFA rankings for African teams from external CSV if available.
    
    Parameters
    ----------
    cutoff_date : pd.Timestamp, optional
        If provided, get rankings as of this date. 
        Otherwise get latest available.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with team rankings
    """
    csv_path = os.path.join(EXTERNAL_DIR, "fifa_rankings.csv")
    
    # Try to load from CSV
    if os.path.exists(csv_path):
        print(f"Loading FIFA rankings from {csv_path}...")
        try:
            df = pd.read_csv(csv_path)
            # Robust date parsing (handle potential repeated headers or bad formats)
            df['date'] = pd.to_datetime(df['date'], errors='coerce')
            df = df.dropna(subset=['date'])
            
            # Filter by date if cutoff provided
            if cutoff_date:
                df = df[df['date'] < cutoff_date].copy()
                print(f"   Filtering rankings before {cutoff_date.strftime('%Y-%m-%d')}")
            
            # Filter for African teams (CAF)
            if 'conf' in df.columns:
                df = df[df['conf'] == 'CAF'].copy()
            
            # Get latest ranking for each team
            # Sort by date (ascending) so last is latest
            df = df.sort_values('date')
            latest_rankings = df.groupby('country').last().reset_index()
            
            # Rename columns to match expected format
            latest_rankings = latest_rankings.rename(columns={
                'country': 'team', 
                'total_points': 'points'
            })
            
            # Ensure numeric columns
            latest_rankings['rank'] = pd.to_numeric(latest_rankings['rank'], errors='coerce')
            latest_rankings['points'] = pd.to_numeric(latest_rankings['points'], errors='coerce')
            
            # Drop rows with invalid rank
            latest_rankings = latest_rankings.dropna(subset=['rank'])
            
            # Standardize team names
            for old_name, new_name in TEAM_NAME_MAPPINGS.items():
                latest_rankings['team'] = latest_rankings['team'].replace(old_name, new_name)
            
            # Select relevant columns
            result = latest_rankings[['team', 'rank', 'points']].copy()
            
            # Check date of rankings used
            latest_date = df['date'].max()
            print(f"   Using rankings from approx: {latest_date.strftime('%Y-%m-%d')}")
            
            return result
            
        except Exception as e:
            print(f"Error reading FIFA rankings CSV: {e}")
            print("   Falling back to hardcoded 2024 rankings.")
    
    # Fallback to hardcoded values if CSV missing or error
    print("Using hardcoded FIFA rankings (Fall 2024)")
    rankings = [

    ]
    
    return pd.DataFrame(rankings)


def get_can_historical_data() -> pd.DataFrame:
    """
    Get historical CAN performance for each team.
    
    Returns
    -------
    pd.DataFrame
        DataFrame with CAN history for each team
    """
    team_history = []
    
    for team in CAN_TEAMS:
        titles = sum(1 for year, data in CAN_HISTORY.items() if data['winner'] == team)
        finals = sum(1 for year, data in CAN_HISTORY.items() if data['runner_up'] == team)
        third_places = sum(1 for year, data in CAN_HISTORY.items() if data['third'] == team)
        
        team_history.append({
            "team": team,
            "can_titles": titles,
            "can_finals": finals,
            "can_third_places": third_places,
            "can_total_podiums": titles + finals + third_places
        })
    
    return pd.DataFrame(team_history)


def save_processed_data(df: pd.DataFrame, filename: str) -> str:
    """
    Save processed DataFrame to the processed data directory.
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save
    filename : str
        Name of the file (without path)
    
    Returns
    -------
    str
        Path to saved file
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    filepath = os.path.join(PROCESSED_DIR, filename)
    df.to_csv(filepath, index=False)
    print(f"Data saved to {filepath}")
    return filepath


if __name__ == "__main__":
    # Test data loading
    print("Loading international results...")
    results = load_international_results()
    print(f"Loaded {len(results)} matches")
    
    print("\nFiltering African matches...")
    african_results = filter_african_matches(results)
    print(f"Found {len(african_results)} African team matches")
    
    print("\nFIFA Rankings:")
    rankings = get_fifa_rankings()
    print(rankings.head(10))
    
    print("\nCAN Historical Data:")
    can_history = get_can_historical_data()
    print(can_history.head(10))
