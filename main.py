#!/usr/bin/env python3
"""
CAN 2025 Winner Prediction - Main Script
=========================================
Run the complete prediction pipeline and generate dashboard.

Usage:
    python main.py
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import CAN2025Predictor
from src.visualization import generate_all_visualizations, create_full_dashboard


def main():
    """Run the complete CAN 2025 prediction pipeline."""
    print("="*70)
    print("       CAN 2025 WINNER PREDICTION SYSTEM")
    print("       Morocco - 27 Qualified Teams")
    print("="*70)
    
    # Initialize predictor
    print("\nInitializing CAN 2025 Predictor...")
    predictor = CAN2025Predictor()
    
    # Load data
    print("\nLoading and processing data...")
    predictor.load_data()
    
    # Train all 3 models
    print("\nTraining prediction models...")
    results = predictor.train_all_models()
    
    # Generate predictions
    print("\nGenerating predictions...")
    predictions = predictor.predict()
    
    # Display results
    print("\n" + "="*70)
    print("       FINAL PREDICTIONS (Ensemble of 3 Models)")
    print("="*70)
    
    print("\nTOP 10 PREDICTIONS:")
    print("-"*70)
    top10 = predictions.head(10)
    for _, row in top10.iterrows():
        medal = ""
        if row['rank'] == 1:
            medal = "1st"
        elif row['rank'] == 2:
            medal = "2nd"
        elif row['rank'] == 3:
            medal = "3rd"
        
        print(f"{medal:3} {row['rank']:2}. {row['team']:20} "
              f"RF: {row['random_forest']:5.1f}%  "
              f"GB: {row['gradient_boosting']:5.1f}%  "
              f"NN: {row['neural_network']:5.1f}%  "
              f"→ Ensemble: {row['ensemble']:5.1f}%")
    
    print("\n" + "="*70)
    print("       GENERATING VISUALIZATIONS")
    print("="*70)
    
    # Generate all visualizations
    generate_all_visualizations(predictor)
    
    # Save predictions to CSV
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
    os.makedirs(output_dir, exist_ok=True)
    predictions.to_csv(os.path.join(output_dir, "predictions.csv"), index=False)
    print(f"\nPredictions saved to outputs/predictions.csv")
    
    # Feature importance
    print("\n" + "="*70)
    print("       TOP 10 FEATURE IMPORTANCE")
    print("="*70)
    importance = predictor.get_feature_importance()
    for i, row in importance.head(10).iterrows():
        bar = "█" * int(row['importance'] * 50)
        print(f"{row['feature']:25} {bar} {row['importance']*100:.1f}%")
    
    # Match simulations
    print("\n" + "="*70)
    print("       MATCH SIMULATIONS")
    print("="*70)
    
    matchups = [
        ("Morocco", "Senegal"),
        ("Nigeria", "Ivory Coast"),
        ("Algeria", "Egypt"),
        ("Cameroon", "Tunisia")
    ]
    
    for team1, team2 in matchups:
        result = predictor.simulate_match(team1, team2)
        print(f"\n{team1} vs {team2}:")
        print(f"  {team1}: {result['team1_win']}%  |  Draw: {result['draw']}%  |  {team2}: {result['team2_win']}%")
    
    print("\n" + "="*70)
    print("       PREDICTION COMPLETE!")
    print("="*70)
    print(f"\nPredicted Winner: {predictions.iloc[0]['team']} ({predictions.iloc[0]['ensemble']:.1f}%)")
    print(f"Runner-up: {predictions.iloc[1]['team']} ({predictions.iloc[1]['ensemble']:.1f}%)")
    print(f"Third: {predictions.iloc[2]['team']} ({predictions.iloc[2]['ensemble']:.1f}%)")
    
    return predictor, predictions


if __name__ == "__main__":
    predictor, predictions = main()
