"""
CAN 2025 Participating Teams
==============================
27 teams qualified for the Africa Cup of Nations 2025 (Morocco)
"""

# CAN 2025 Participants - Official list with normalized English names
CAN_2025_TEAMS = [
    "South Africa",
    "Algeria",
    "Benin",
    "Botswana",
    "Burkina Faso",
    "Cameroon",
    "Comoros",
    "Ivory Coast",       # Tenante du titre (Defending champion)
    "Egypt",
    "Gabon",
    "Guinea",
    "Equatorial Guinea",
    "Liberia",
    "Mali",
    "Morocco",           # Pays hôte (Host country)
    "Mauritania",
    "Mozambique",
    "Nigeria",
    "DR Congo",
    "Senegal",
    "Sudan",
    "South Sudan",
    "Tanzania",
    "Tunisia",
    "Uganda",
    "Zambia",
    "Zimbabwe"
]

# French to English name mapping for reference
NAME_MAPPING_FR_EN = {
    "Afrique du Sud": "South Africa",
    "Algérie": "Algeria",
    "Bénin": "Benin",
    "Burkina Faso": "Burkina Faso",
    "Cameroun": "Cameroon",
    "Comores": "Comoros",
    "Côte d'Ivoire": "Ivory Coast",
    "Égypte": "Egypt",
    "Guinée": "Guinea",
    "Guinée équatoriale": "Equatorial Guinea",
    "Libéria": "Liberia",
    "Maroc": "Morocco",
    "Mauritanie": "Mauritania",
    "Nigéria": "Nigeria",
    "RD Congo": "DR Congo",
    "Sénégal": "Senegal",
    "Soudan": "Sudan",
    "Soudan du Sud": "South Sudan",
    "Tanzanie": "Tanzania",
    "Tunisie": "Tunisia",
    "Ouganda": "Uganda",
    "Zambie": "Zambia"
}

# Team metadata
TEAM_INFO = {
    "Morocco": {"status": "host", "group": "A"},
    "Ivory Coast": {"status": "defending_champion", "group": "TBD"},
    "Algeria": {"status": "qualified", "group": "TBD"},
    "Senegal": {"status": "qualified", "group": "TBD"},
    "Nigeria": {"status": "qualified", "group": "TBD"},
    "Egypt": {"status": "qualified", "group": "TBD"},
    "Cameroon": {"status": "qualified", "group": "TBD"},
    "Tunisia": {"status": "qualified", "group": "TBD"},
    "Ghana": {"status": "not_qualified", "group": None},  # Notable absence
}


def get_can_2025_teams():
    """Return list of CAN 2025 participating teams."""
    return CAN_2025_TEAMS.copy()


def is_can_2025_participant(team_name: str) -> bool:
    """Check if a team is participating in CAN 2025."""
    return team_name in CAN_2025_TEAMS


if __name__ == "__main__":
    print("CAN 2025 Participants (27 teams):")
    print("=" * 40)
    for i, team in enumerate(CAN_2025_TEAMS, 1):
        status = ""
        if team == "Morocco":
            status = " (Host)"
        elif team == "Ivory Coast":
            status = " (Defending Champion)"
        print(f"{i:2}. {team}{status}")
