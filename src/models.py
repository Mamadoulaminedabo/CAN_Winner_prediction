"""
CAN 2025 Prediction Models
===========================
Three distinct Machine Learning models for predicting the CAN 2025 winner:
1. Random Forest Classifier
2. Gradient Boosting / XGBoost
3. Neural Network (MLP)

All models focus exclusively on the 27 qualified teams.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

try:
    import xgboost as xgb
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")


class CAN2025Predictor:
    """
    Advanced predictor for CAN 2025 using 3 different ML models.
    
    Models:
    1. Random Forest - Ensemble of decision trees
    2. Gradient Boosting - Sequential boosting
    3. Neural Network - Multi-layer Perceptron
    """
    
    def __init__(self):
        # Import CAN 2025 teams
        try:
            from .can_2025_teams import CAN_2025_TEAMS
            self.teams = CAN_2025_TEAMS
        except ImportError:
            self.teams = [
                "South Africa", "Algeria", "Benin", "Botswana", "Burkina Faso",
                "Cameroon", "Comoros", "Ivory Coast", "Egypt", "Gabon",
                "Guinea", "Equatorial Guinea", "Liberia", "Mali", "Morocco",
                "Mauritania", "Mozambique", "Nigeria", "DR Congo", "Senegal",
                "Sudan", "South Sudan", "Tanzania", "Tunisia", "Uganda",
                "Zambia", "Zimbabwe"
            ]
        
        # Initialize 3 models
        self.model_rf = None  # Random Forest
        self.model_gb = None  # Gradient Boosting
        self.model_nn = None  # Neural Network
        
        self.scaler = StandardScaler()
        self.feature_columns = None
        self.feature_matrix = None
        self.predictions = {}
        
    def load_data(self, exclude_2025: bool = True) -> pd.DataFrame:
        """Load and prepare feature matrix for CAN 2025 teams using ALL historical data.
        
        Parameters
        ----------
        exclude_2025 : bool
            If True, exclude 2025 matches from training to prevent data leakage.
            This ensures the model doesn't "cheat" by seeing future results.
        """
        from .data_scraper import (
            get_fifa_rankings,
            get_can_historical_data,
            ensure_data_available
        )
        from .features import create_team_feature_matrix
        
        # Ensure data is available (download from GitHub if needed)
        ensure_data_available()
        
        # Temporal cutoff to prevent data leakage
        CUTOFF_DATE = pd.Timestamp('2025-01-01')
        
        # Load FULL raw data (all international matches since 1872)
        raw_path = os.path.join(RAW_DIR, "results.csv")
        
        print("Loading FULL international results (all history)...")
        all_results = pd.read_csv(raw_path)
        all_results['date'] = pd.to_datetime(all_results['date'])
        
        print(f"   Total matches in database: {len(all_results):,}")
        print(f"   Date range: {all_results['date'].min().strftime('%Y-%m-%d')} to {all_results['date'].max().strftime('%Y-%m-%d')}")
        
        # Load shootout data for knockout stage performance
        shootouts_path = os.path.join(RAW_DIR, "shootouts.csv")
        shootouts_df = None
        if os.path.exists(shootouts_path):
            shootouts_df = pd.read_csv(shootouts_path)
            shootouts_df['date'] = pd.to_datetime(shootouts_df['date'])
            # Exclude 2025 shootouts
            if exclude_2025:
                shootouts_df = shootouts_df[shootouts_df['date'] < CUTOFF_DATE].copy()
            print(f"Loaded {len(shootouts_df)} penalty shootouts for feature extraction")
        
        # CRITICAL: Exclude 2025 data to prevent temporal leakage
        if exclude_2025:
            total_before = len(all_results)
            all_results = all_results[all_results['date'] < CUTOFF_DATE].copy()
            excluded = total_before - len(all_results)
            print(f"TEMPORAL SPLIT: Excluded {excluded} matches from 2025 (preventing data leakage)")
            print(f"   Training on data from {all_results['date'].min().strftime('%Y-%m-%d')} to {all_results['date'].max().strftime('%Y-%m-%d')}")
        
        # Filter to only include matches involving CAN 2025 teams
        mask = (all_results['home_team'].isin(self.teams)) | (all_results['away_team'].isin(self.teams))
        can_matches = all_results[mask].copy()
        print(f"Found {len(can_matches):,} matches involving CAN 2025 teams")
        print(f"   Oldest match: {can_matches['date'].min().strftime('%Y-%m-%d')}")
        
        # Load supplementary data
        ranking_cutoff = CUTOFF_DATE if exclude_2025 else None
        fifa_rankings = get_fifa_rankings(cutoff_date=ranking_cutoff)
        can_history = get_can_historical_data()
        
        # Create feature matrix for 27 teams (now includes shootout features!)
        self.feature_matrix = create_team_feature_matrix(
            self.teams,
            can_matches,
            fifa_rankings,
            can_history,
            shootouts_df
        )
        
        print(f"Created feature matrix for {len(self.teams)} teams")
        print(f"   Features: {len(self.feature_matrix.columns) - 1} (including shootout stats)")
        return self.feature_matrix
    
    def _prepare_features(self, df: pd.DataFrame) -> np.ndarray:
        """Prepare and scale features."""
        exclude_cols = ['team']
        self.feature_columns = [col for col in df.columns if col not in exclude_cols]
        X = df[self.feature_columns].values
        return X
    
    def _create_strength_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Create synthetic strength labels for training."""
        # Calculate composite strength score
        strength_scores = (
            df['fifa_rank_normalized'].fillna(0) * 30 +
            df['can_experience_score'].fillna(0) * 2 +
            df['win_rate'].fillna(0) * 25 +
            df['form_5'].fillna(0) * 20 +
            df['points_per_game'].fillna(0) * 10 +
            df['goals_per_game'].fillna(0) * 5 +
            (1 - df['goals_conceded_per_game'].fillna(1) / 5) * 5 +
            df['clean_sheet_rate'].fillna(0) * 3
        )
        
        # Convert to 5 tiers
        labels = pd.qcut(strength_scores, q=5, labels=[0, 1, 2, 3, 4], duplicates='drop')
        return labels.values.astype(int)
    
    def train_all_models(self) -> Dict:
        """Train all 3 prediction models with overfitting detection."""
        if self.feature_matrix is None:
            self.load_data()
        
        X = self._prepare_features(self.feature_matrix)
        X_scaled = self.scaler.fit_transform(X)
        y = self._create_strength_labels(self.feature_matrix)
        
        results = {}
        
        print("\n" + "="*60)
        print("   OVERFITTING DETECTION: Train vs Validation Scores")
        print("="*60)
        
        # Model 1: Random Forest
        print("\nTraining Random Forest...")
        self.model_rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=4,
            min_samples_split=10,
            min_samples_leaf=4,
            random_state=42,
            class_weight='balanced'
        )
        self.model_rf.fit(X_scaled, y)
        
        # Overfitting check: train score vs CV score
        rf_train_score = self.model_rf.score(X_scaled, y)
        rf_cv_scores = cross_val_score(self.model_rf, X_scaled, y, cv=3)
        rf_cv_mean = rf_cv_scores.mean()
        rf_overfit_gap = rf_train_score - rf_cv_mean
        
        results['random_forest'] = {
            'train_score': rf_train_score,
            'cv_mean': rf_cv_mean,
            'cv_std': rf_cv_scores.std(),
            'overfit_gap': rf_overfit_gap,
            'model': 'Random Forest'
        }
        print(f"   Train Score: {rf_train_score:.3f}")
        print(f"   CV Score:    {rf_cv_mean:.3f} (±{rf_cv_scores.std():.3f})")
        print(f"   Overfit Gap: {rf_overfit_gap:.3f}" + (" HIGH" if rf_overfit_gap > 0.15 else " OK"))
        
        # Model 2: Gradient Boosting / XGBoost
        print("\nTraining Gradient Boosting...")
        if HAS_XGBOOST:
            self.model_gb = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                eval_metric='mlogloss',
                verbosity=0
            )
        else:
            self.model_gb = GradientBoostingClassifier(
                n_estimators=100,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42
            )
        self.model_gb.fit(X_scaled, y)
        
        # Overfitting check
        gb_train_score = self.model_gb.score(X_scaled, y)
        gb_cv_scores = cross_val_score(self.model_gb, X_scaled, y, cv=3)
        gb_cv_mean = gb_cv_scores.mean()
        gb_overfit_gap = gb_train_score - gb_cv_mean
        
        results['gradient_boosting'] = {
            'train_score': gb_train_score,
            'cv_mean': gb_cv_mean,
            'cv_std': gb_cv_scores.std(),
            'overfit_gap': gb_overfit_gap,
            'model': 'XGBoost' if HAS_XGBOOST else 'Gradient Boosting'
        }
        print(f"   Train Score: {gb_train_score:.3f}")
        print(f"   CV Score:    {gb_cv_mean:.3f} (±{gb_cv_scores.std():.3f})")
        print(f"   Overfit Gap: {gb_overfit_gap:.3f}" + (" HIGH" if gb_overfit_gap > 0.15 else " OK"))
        
        # Model 3: Neural Network (MLP)
        print("\nTraining Neural Network...")
        self.model_nn = MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation='relu',
            solver='adam',
            alpha=0.1,
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.2
        )
        self.model_nn.fit(X_scaled, y)
        
        # Overfitting check
        nn_train_score = self.model_nn.score(X_scaled, y)
        nn_cv_scores = cross_val_score(self.model_nn, X_scaled, y, cv=3)
        nn_cv_mean = nn_cv_scores.mean()
        nn_overfit_gap = nn_train_score - nn_cv_mean
        
        results['neural_network'] = {
            'train_score': nn_train_score,
            'cv_mean': nn_cv_mean,
            'cv_std': nn_cv_scores.std(),
            'overfit_gap': nn_overfit_gap,
            'model': 'Neural Network (MLP)'
        }
        print(f"   Train Score: {nn_train_score:.3f}")
        print(f"   CV Score:    {nn_cv_mean:.3f} (±{nn_cv_scores.std():.3f})")
        print(f"   Overfit Gap: {nn_overfit_gap:.3f}" + (" HIGH" if nn_overfit_gap > 0.15 else " OK"))
        
        # Summary
        print("\n" + "-"*60)
        avg_overfit = (rf_overfit_gap + gb_overfit_gap + nn_overfit_gap) / 3
        print(f"Average Overfit Gap: {avg_overfit:.3f}")
        if avg_overfit > 0.20:
            print("WARNING: High overfitting detected! Model may not generalize well.")
        elif avg_overfit > 0.10:
            print("CAUTION: Moderate overfitting. Consider more regularization.")
        else:
            print("Overfitting levels acceptable.")
        print("-"*60)
        
        return results
    
    def predict(self) -> pd.DataFrame:
        """Generate predictions from all 3 models."""
        if self.model_rf is None:
            self.train_all_models()
        
        X = self._prepare_features(self.feature_matrix)
        X_scaled = self.scaler.transform(X)
        
        # Get probabilities from each model
        rf_probs = self.model_rf.predict_proba(X_scaled)
        gb_probs = self.model_gb.predict_proba(X_scaled)
        nn_probs = self.model_nn.predict_proba(X_scaled)
        
        # Calculate strength scores (weighted by class)
        weights = np.array([0, 0.1, 0.2, 0.3, 0.4])
        
        rf_strength = np.average(rf_probs, axis=1, weights=weights[:rf_probs.shape[1]])
        gb_strength = np.average(gb_probs, axis=1, weights=weights[:gb_probs.shape[1]])
        nn_strength = np.average(nn_probs, axis=1, weights=weights[:nn_probs.shape[1]])
        
        # Feature-based strength
        feature_strength = self._calculate_feature_strength()
        
        # Normalize each model's predictions
        rf_prob = (rf_strength / rf_strength.sum()) * 100
        gb_prob = (gb_strength / gb_strength.sum()) * 100
        nn_prob = (nn_strength / nn_strength.sum()) * 100
        feature_prob = (feature_strength / feature_strength.sum()) * 100
        
        # Ensemble prediction (weighted average)
        ensemble_prob = (rf_prob * 0.3 + gb_prob * 0.3 + nn_prob * 0.2 + feature_prob * 0.2)
        
        # Create results DataFrame
        results = pd.DataFrame({
            'team': self.feature_matrix['team'],
            'random_forest': rf_prob.round(2),
            'gradient_boosting': gb_prob.round(2),
            'neural_network': nn_prob.round(2),
            'ensemble': ensemble_prob.round(2)
        })
        
        # Sort by ensemble prediction
        results = results.sort_values('ensemble', ascending=False).reset_index(drop=True)
        results['rank'] = range(1, len(results) + 1)
        
        # Reorder columns
        results = results[['rank', 'team', 'random_forest', 'gradient_boosting', 
                          'neural_network', 'ensemble']]
        
        self.predictions = results
        return results
    
    def _calculate_feature_strength(self) -> np.ndarray:
        """Calculate strength directly from features."""
        df = self.feature_matrix
        
        strength = (
            df['fifa_rank_normalized'].fillna(0).values * 25 +
            df['can_titles'].fillna(0).values * 10 +
            df['can_total_podiums'].fillna(0).values * 5 +
            df['win_rate'].fillna(0).values * 20 +
            df['form_5'].fillna(0).values * 15 +
            df['points_per_game'].fillna(0).values * 10 +
            df['goals_per_game'].fillna(0).values * 5 +
            (1 - df['goals_conceded_per_game'].fillna(1).values / 5) * 5 +
            df['clean_sheet_rate'].fillna(0).values * 5
        )
        
        # Ensure all positive
        strength = np.maximum(strength, 0.01)
        
        return strength
    
    def simulate_match(self, team1: str, team2: str) -> Dict:
        """
        Simulate a match between two teams using ML models.
        
        Uses feature comparison and historical head-to-head to predict winner.
        """
        if self.feature_matrix is None:
            self.load_data()
        
        if self.model_rf is None:
            self.train_all_models()
        
        # Get team features
        t1_row = self.feature_matrix[self.feature_matrix['team'] == team1]
        t2_row = self.feature_matrix[self.feature_matrix['team'] == team2]
        
        if len(t1_row) == 0 or len(t2_row) == 0:
            return {"error": "Team not found", "team1": team1, "team2": team2}
        
        t1_features = t1_row.iloc[0]
        t2_features = t2_row.iloc[0]
        
        # Calculate strength scores using multiple factors
        t1_strength = self._calculate_team_strength(t1_features)
        t2_strength = self._calculate_team_strength(t2_features)
        
        # Use ML model predictions for additional weight
        t1_pred = self._get_team_ml_score(team1)
        t2_pred = self._get_team_ml_score(team2)
        
        # Combine feature strength (60%) and ML prediction (40%)
        t1_total = t1_strength * 0.6 + t1_pred * 0.4
        t2_total = t2_strength * 0.6 + t2_pred * 0.4
        
        # Home advantage factor (slight boost for team1 if not neutral)
        home_boost = 1.05
        t1_total *= home_boost
        
        # Calculate probabilities
        total = t1_total + t2_total
        t1_win_prob = (t1_total / total) * 100
        t2_win_prob = (t2_total / total) * 100
        
        # Calculate draw probability based on team similarity
        strength_diff = abs(t1_total - t2_total) / max(t1_total, t2_total)
        base_draw = 20  # Base 20% draw chance
        draw_prob = base_draw * (1 - strength_diff)  # More similar = higher draw chance
        draw_prob = max(10, min(30, draw_prob))  # Clamp between 10-30%
        
        # Adjust win probabilities to account for draw
        remaining = 100 - draw_prob
        t1_win_final = (t1_win_prob / 100) * remaining
        t2_win_final = (t2_win_prob / 100) * remaining
        
        # Determine predicted winner
        if abs(t1_win_final - t2_win_final) < 5:
            predicted_winner = "Draw likely"
            predicted_result = "D"
        elif t1_win_final > t2_win_final:
            predicted_winner = team1
            predicted_result = "1"
        else:
            predicted_winner = team2
            predicted_result = "2"
        
        return {
            'team1': team1,
            'team2': team2,
            'team1_win': round(t1_win_final, 1),
            'draw': round(draw_prob, 1),
            'team2_win': round(t2_win_final, 1),
            'predicted_winner': predicted_winner,
            'predicted_result': predicted_result,
            'confidence': round(max(t1_win_final, t2_win_final, draw_prob), 1)
        }
    
    def _calculate_team_strength(self, features: pd.Series) -> float:
        """Calculate team strength from features."""
        strength = 0
        
        # FIFA ranking (inverted - lower is better)
        fifa_rank = features.get('fifa_rank', 100)
        strength += max(0, (200 - fifa_rank) / 200) * 25
        
        # Win rate
        strength += features.get('win_rate', 0) * 25
        
        # Recent form
        strength += features.get('form_5', 0) * 20
        
        # Goals per game
        strength += min(features.get('goals_per_game', 0) / 3, 1) * 10
        
        # Clean sheet rate
        strength += features.get('clean_sheet_rate', 0) * 10
        
        # CAN experience
        strength += min(features.get('can_titles', 0) / 3, 1) * 5
        strength += min(features.get('can_total_podiums', 0) / 5, 1) * 5
        
        return max(strength, 1)
    
    def _get_team_ml_score(self, team: str) -> float:
        """Get team's ML prediction score."""
        if isinstance(self.predictions, pd.DataFrame) and not self.predictions.empty:
            pred = self.predictions[self.predictions['team'] == team]
            if len(pred) > 0:
                return pred.iloc[0]['ensemble']
        return 3.5  # Default middle score
    
    def predict_match_winner(self, team1: str, team2: str) -> str:
        """
        Predict the winner of a match.
        
        Returns: team1 name, team2 name, or "Draw"
        """
        result = self.simulate_match(team1, team2)
        if 'error' in result:
            return "Unknown"
        return result['predicted_winner']
    
    def validate_predictions(self, actual_matches: List[Dict]) -> Dict:
        """
        Validate model predictions against actual match results.
        
        Parameters
        ----------
        actual_matches : List[Dict]
            List of dicts with keys: home, away, winner
            (winner can be home team name, away team name, or "Draw")
        
        Returns
        -------
        Dict with accuracy statistics
        """
        if self.feature_matrix is None:
            self.load_data()
        if self.model_rf is None:
            self.train_all_models()
        
        correct = 0
        incorrect = 0
        draws = 0
        results = []
        
        for match in actual_matches:
            home = match['home']
            away = match['away']
            actual_winner = match['winner']
            
            # Get prediction
            prediction = self.simulate_match(home, away)
            
            if 'error' in prediction:
                continue
            
            predicted = prediction['predicted_winner']
            
            # Check if actual was a draw
            is_draw = actual_winner.lower() in ['draw', 'match nul', 'nul']
            
            if is_draw:
                draws += 1
                status = 'draw'
            elif predicted == actual_winner or predicted == "Draw likely":
                correct += 1
                status = 'correct'
            else:
                incorrect += 1
                status = 'incorrect'
            
            results.append({
                'home': home,
                'away': away,
                'predicted': predicted,
                'actual': actual_winner,
                'status': status,
                'home_prob': prediction['team1_win'],
                'draw_prob': prediction['draw'],
                'away_prob': prediction['team2_win']
            })
        
        total = correct + incorrect + draws
        decisive = correct + incorrect
        accuracy = (correct / decisive * 100) if decisive > 0 else 0
        
        return {
            'total_matches': total,
            'correct': correct,
            'incorrect': incorrect,
            'draws': draws,
            'accuracy': round(accuracy, 1),
            'results': results
        }
    
    def get_feature_importance(self) -> pd.DataFrame:
        """Get feature importance from Random Forest."""
        if self.model_rf is None:
            return pd.DataFrame()
        
        importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.model_rf.feature_importances_
        })
        
        return importance.sort_values('importance', ascending=False).reset_index(drop=True)
    
    def save_models(self, filename: str = "can2025_models.joblib") -> str:
        """Save all trained models."""
        os.makedirs(MODELS_DIR, exist_ok=True)
        filepath = os.path.join(MODELS_DIR, filename)
        
        model_data = {
            'model_rf': self.model_rf,
            'model_gb': self.model_gb,
            'model_nn': self.model_nn,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'teams': self.teams
        }
        
        joblib.dump(model_data, filepath)
        print(f"Models saved to {filepath}")
        return filepath
    
    def load_models(self, filename: str = "can2025_models.joblib") -> None:
        """Load trained models."""
        filepath = os.path.join(MODELS_DIR, filename)
        model_data = joblib.load(filepath)
        
        self.model_rf = model_data['model_rf']
        self.model_gb = model_data['model_gb']
        self.model_nn = model_data['model_nn']
        self.scaler = model_data['scaler']
        self.feature_columns = model_data['feature_columns']
        self.teams = model_data['teams']
        
        print(f"Models loaded from {filepath}")


def run_predictions():
    """Run full prediction pipeline."""
    print("="*60)
    print("       CAN 2025 WINNER PREDICTION")
    print("       27 Qualified Teams")
    print("="*60)
    
    predictor = CAN2025Predictor()
    predictor.load_data()
    predictor.train_all_models()
    
    print("\n" + "="*60)
    print("       PREDICTIONS")
    print("="*60)
    
    predictions = predictor.predict()
    
    print("\nTop 10 Predictions (Ensemble):")
    print(predictions.head(10).to_string(index=False))
    
    print("\nFeature Importance (Top 10):")
    importance = predictor.get_feature_importance()
    print(importance.head(10).to_string(index=False))
    
    return predictor, predictions


if __name__ == "__main__":
    predictor, predictions = run_predictions()
