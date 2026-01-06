#!/usr/bin/env python3
"""
Generate CAN 2025 Validation Dashboard
======================================
Uses the exact design from validation_dashboard_bracket.html
and injects real ML model predictions.

Usage:
    python generate_dashboard.py
"""

import os
import sys
import json
import pandas as pd
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.models import CAN2025Predictor
from src.visualization import generate_all_visualizations


# Team name mapping French -> English
NAME_MAP = {
    "Maroc": "Morocco", "Comores": "Comoros", "Mali": "Mali", "Zambie": "Zambia",
    "Afrique du Sud": "South Africa", "Angola": "Angola", "Égypte": "Egypt",
    "Zimbabwe": "Zimbabwe", "RD Congo": "DR Congo", "Bénin": "Benin",
    "Sénégal": "Senegal", "Botswana": "Botswana", "Nigeria": "Nigeria",
    "Tanzanie": "Tanzania", "Tunisie": "Tunisia", "Ouganda": "Uganda",
    "Burkina Faso": "Burkina Faso", "Guinée équatoriale": "Equatorial Guinea",
    "Algérie": "Algeria", "Soudan": "Sudan", "Côte d'Ivoire": "Ivory Coast",
    "Mozambique": "Mozambique", "Cameroun": "Cameroon", "Gabon": "Gabon"
}


def load_actual_results():
    """Load actual CAN 2025 match results from CSV."""
    csv_path = os.path.join(os.path.dirname(__file__), "data", "external", "Actual_can.csv")
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return []
    
    df = pd.read_csv(csv_path)
    matches = []
    
    for _, row in df.iterrows():
        home_fr = row['Équipe 1']
        away_fr = row['Équipe 2']
        home = NAME_MAP.get(home_fr, home_fr)
        away = NAME_MAP.get(away_fr, away_fr)
        
        winner_raw = str(row['Vainqueur/Note'])
        if 'nul' in winner_raw.lower():
            winner_fr = "Match nul"
        else:
            winner_fr = winner_raw.split(' (')[0]
        
        matches.append({
            'date': row['Date'],
            'phase': row['Phase'],
            'home': home_fr,
            'away': away_fr,
            'scoreH': int(row['Score Équipe 1']),
            'scoreA': int(row['Score Équipe 2']),
            'winner': winner_fr
        })
    
    return matches


def generate_predictions_js(predictor):
    """Generate predictions JavaScript object from model."""
    predictions = {}
    
    if isinstance(predictor.predictions, pd.DataFrame) and not predictor.predictions.empty:
        for _, row in predictor.predictions.iterrows():
            predictions[row['team']] = round(row['ensemble'], 1)
    
    return predictions


def main():
    print("="*60)
    print("   GENERATING CAN 2025 VALIDATION DASHBOARD")
    print("="*60)
    
    # Initialize and train predictor
    print("\nLoading ML model...")
    predictor = CAN2025Predictor()
    predictor.load_data()
    predictor.train_all_models()
    predictions_df = predictor.predict()

    # Save trained models
    print("\nSaving trained models...")
    predictor.save_models()
    
    # Generate visualizations
    try:
        generate_all_visualizations(predictor)
    except Exception as e:
        print(f"Warning: Could not generate visualizations: {e}")

    # Generate predictions dict
    print("\nGenerating predictions data...")
    predictions = generate_predictions_js(predictor)
    
    print(f"   Top 5 teams:")
    sorted_preds = sorted(predictions.items(), key=lambda x: x[1], reverse=True)[:5]
    for team, prob in sorted_preds:
        print(f"      {team}: {prob}%")
    
    # Load actual results
    print("\nLoading actual CAN 2025 results...")
    matches = load_actual_results()
    print(f"   Found {len(matches)} matches")
    
    # Read template HTML
    template_path = os.path.join(os.path.dirname(__file__), "validation_dashboard_bracket.html")
    
    if not os.path.exists(template_path):
        print(f"Template not found: {template_path}")
        return
    
    with open(template_path, 'r', encoding='utf-8') as f:
        html = f.read()
    
    # Replace the predictions object with real data
    predictions_js = json.dumps(predictions, indent=12, ensure_ascii=False)
    
    # Find and replace the predictions object in the HTML
    pattern = r'const predictions = \{[^}]+\};'
    replacement = f'const predictions = {predictions_js};'
    html = re.sub(pattern, replacement, html, flags=re.DOTALL)
    
    # Replace actualMatches with our data
    matches_js = json.dumps(matches, indent=12, ensure_ascii=False)
    pattern2 = r'const actualMatches = \[[^\]]+\];'
    replacement2 = f'const actualMatches = {matches_js};'
    html = re.sub(pattern2, replacement2, html, flags=re.DOTALL)
    
    # Update the title to show it's generated
    html = html.replace(
        '<title>🏆 CAN 2025 - Validation des Prédictions</title>',
        '<title>CAN 2025 - Validation ML (Genere)</title>'
    )
    
    # Add generated note
    html = html.replace(
        '<p>Comparaison entre nos prédictions ML et les résultats réels</p>',
        '<p>Comparaison entre nos prédictions ML et les résultats réels</p>\n            <p style="color: #10b981; font-size: 0.9rem; margin-top: 0.5rem;">Dashboard généré automatiquement avec les vraies données du modèle</p>'
    )
    
    # Save
    output_path = os.path.join(os.path.dirname(__file__), "outputs", "validation_dashboard.html")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
    
    print(f"\nDashboard saved to: {output_path}")
    
    # Open in browser
    import webbrowser
    webbrowser.open(f"file://{output_path}")
    
    print("\nDone! Dashboard opened in browser.")


if __name__ == "__main__":
    main()
