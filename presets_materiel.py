# -*- coding: utf-8 -*-
"""Presets de matériel roulant : masse en marche et coefficients de Davis.

Source : tableur « valeurs mr.xlsx » (Drive de Balraj, 2026-12-01).
Les colonnes brutes du tableur sont par rame : A en kN, B en kN/(km/h),
C en N/(km/h)². Les champs de l'app sont par tonne : N/t, N/t/(km/h), N/t/(km/h)².
"""

PERSONNALISE = "Personnalisé"

_ENERGIES = {"Diesel": "diesel", "Electrique": "electrique", "Bimode": "bimode", "Batteries": "batterie"}

# (énergie, matériel, tonnage en marche, A kN, B kN/(km/h), C N/(km/h)²)
_TABLEUR = (
    ("Diesel", "Monocaisse léger", 20, 0.35, 0.002, 0.1),
    ("Electrique", "Monocaisse léger", 20, 0.35, 0.002, 0.1),
    ("Bimode", "Monocaisse léger", 22, 0.39, 0.0022, 0.1),
    ("Batteries", "Monocaisse léger", 25, 0.43, 0.0025, 0.1),
    ("Diesel", "Monocaisse", 50, 0.7, 0.005, 0.175),
    ("Electrique", "Monocaisse", 50, 0.7, 0.005, 0.175),
    ("Bimode", "Monocaisse", 53, 0.75, 0.0055, 0.175),
    ("Batteries", "Monocaisse", 55, 0.8, 0.006, 0.175),
    ("Diesel", "Bicaisse", 100, 1, 0.01, 0.3),
    ("Electrique", "Bicaisse", 100, 1, 0.01, 0.3),
    ("Bimode", "Bicaisse", 105, 1.05, 0.0105, 0.3),
    ("Batteries", "Bicaisse", 110, 1.1, 0.011, 0.3),
    ("Diesel", "Tricaisse", 130, 1.2, 0.015, 0.35),
    ("Electrique", "Tricaisse", 130, 1.2, 0.015, 0.35),
    ("Bimode", "Tricaisse", 135, 1.25, 0.0155, 0.35),
    ("Batteries", "Tricaisse", 140, 1.3, 0.016, 0.35),
    ("Diesel", "Quadricaisse", 165, 1.5, 0.02, 0.42),
    ("Electrique", "Quadricaisse", 165, 1.5, 0.02, 0.42),
    ("Bimode", "Quadricaisse", 170, 1.55, 0.0206, 0.42),
    ("Batteries", "Quadricaisse", 180, 1.64, 0.0215, 0.42),
)


def _valeurs(masse_t, a_kn, b_kn_kmh, c_n_kmh2):
    return {
        "masse_tonne": masse_t,
        "davis_A_N_t": round(1000 * a_kn / masse_t, 2),
        "davis_B_N_t_kph": round(1000 * b_kn_kmh / masse_t, 3),
        "davis_C_N_t_kph2": round(c_n_kmh2 / masse_t, 4),
    }


PRESETS = {
    _ENERGIES[energie]: {}
    for energie in _ENERGIES
}
for _energie, _materiel, *_chiffres in _TABLEUR:
    PRESETS[_ENERGIES[_energie]][_materiel] = _valeurs(*_chiffres)


def noms_presets(type_materiel):
    return [PERSONNALISE, *PRESETS.get(type_materiel, {})]


def valeurs_preset(type_materiel, nom):
    return PRESETS.get(type_materiel, {}).get(nom)


def preset_correspondant(type_materiel, params):
    """Nom du preset dont les valeurs sont celles de `params`, sinon « Personnalisé »."""
    for nom, valeurs in PRESETS.get(type_materiel, {}).items():
        if all(abs(float(params.get(k, -1)) - v) < 1e-9 for k, v in valeurs.items()):
            return nom
    return PERSONNALISE
