# -*- coding: utf-8 -*-
"""Vérifie le format des scénarios livrés et chaque règle de validate_scenario."""

import copy
import json

import pytest

from scenarios_manager import SCENARIOS_DIR, migrate_scenario, validate_scenario

FICHIERS = sorted(SCENARIOS_DIR.rglob("*.json"))


def _fatales(erreurs):
    return [e for e in erreurs if not e.startswith("⚠️")]


def _avertissements(erreurs):
    return [e for e in erreurs if e.startswith("⚠️")]


def _scenario_valide():
    return {
        "schema_version": 1,
        "service": {"heure_debut": "06:00", "heure_fin": "22:30"},
        "infrastructure": {"gares": [
            {"gare": "A", "distance": 0.0, "infra": "VE", "electrification": "F"},
            {"gare": "B", "distance": 10.0, "infra": "D", "electrification": "C25"},
            {"gare": "C", "distance": 20.0, "infra": "F", "electrification": "R500"},
            {"gare": "D", "distance": 30.0, "infra": "VE", "electrification": "C1500"},
        ]},
        "missions": [{
            "origine": "A", "terminus": "D", "frequence": 1.0,
            "temps_trajet": 30, "reference_minutes": "15,45",
            "type_materiel": "batterie",
            "passing_points": [
                {"gare": "B", "time_offset_min": 10, "arret_commercial": True, "duree_arret_min": 1},
                {"gare": "C", "time_offset_min": 20, "arret_commercial": False, "duree_arret_min": 0},
            ],
            "passing_points_retour": [],
        }],
    }


def test_scenario_de_reference_est_valide():
    assert validate_scenario(_scenario_valide()) == []


@pytest.mark.parametrize("chemin", FICHIERS, ids=lambda p: p.relative_to(SCENARIOS_DIR).as_posix())
def test_scenario_livre_sans_erreur_fatale(chemin):
    scenario = migrate_scenario(json.loads(chemin.read_text(encoding="utf-8")))
    assert _fatales(validate_scenario(scenario)) == []


def test_des_scenarios_sont_livres():
    assert FICHIERS


def _avec(modif):
    s = copy.deepcopy(_scenario_valide())
    modif(s)
    return validate_scenario(s)


def _set_gare(i, champ, valeur):
    return lambda s: s["infrastructure"]["gares"][i].__setitem__(champ, valeur)


def _set_mission(champ, valeur):
    return lambda s: s["missions"][0].__setitem__(champ, valeur)


@pytest.mark.parametrize("champ", ["heure_debut", "heure_fin"])
@pytest.mark.parametrize("valeur", ["6h", "24:00", "12:60", "", None, 600])
def test_heure_de_service_invalide_avertit(champ, valeur):
    erreurs = _avec(lambda s: s["service"].__setitem__(champ, valeur))
    assert any(champ in e for e in _avertissements(erreurs))
    assert _fatales(erreurs) == []


@pytest.mark.parametrize("infra", ["X", "", None, "ve", "Terminus"])
def test_infra_hors_ve_f_d_est_fatale(infra):
    erreurs = _avec(_set_gare(1, "infra", infra))
    assert any("infra" in e for e in _fatales(erreurs))


@pytest.mark.parametrize("elec", ["X", "R", "R5.5", "C3000", "", "0", "r-1"])
def test_electrification_invalide_avertit(elec):
    erreurs = _avec(_set_gare(1, "electrification", elec))
    assert any("electrification" in e for e in _avertissements(erreurs))
    assert _fatales(erreurs) == []


def test_electrification_non_chaine_est_fatale():
    erreurs = _avec(_set_gare(1, "electrification", 0))
    assert any("electrification" in e for e in _fatales(erreurs))


@pytest.mark.parametrize("elec", ["C1500", "C25", "F", "R0", "R500", "R12000"])
def test_electrification_valide_accepte(elec):
    assert _avec(_set_gare(1, "electrification", elec)) == []


@pytest.mark.parametrize("distance", [5.0, 10.0])
def test_distance_non_croissante_avertit(distance):
    # La gare C (20 km) est ramenée à la distance de B (10 km) ou en dessous.
    erreurs = _avec(_set_gare(2, "distance", distance))
    assert any("distance croissante" in e for e in _avertissements(erreurs))
    assert _fatales(erreurs) == []


def test_distance_non_numerique_est_fatale():
    erreurs = _avec(_set_gare(1, "distance", "dix"))
    assert any("distance" in e for e in _fatales(erreurs))


@pytest.mark.parametrize("freq", [0, -1.0])
def test_frequence_non_positive_avertit(freq):
    erreurs = _avec(_set_mission("frequence", freq))
    assert any("frequence" in e for e in _avertissements(erreurs))
    assert _fatales(erreurs) == []


def test_frequence_non_numerique_est_fatale():
    erreurs = _avec(_set_mission("frequence", "1"))
    assert any("frequence" in e for e in _fatales(erreurs))


@pytest.mark.parametrize("tt", [0, -5, "30", None])
def test_temps_trajet_non_positif_ou_non_numerique_est_fatal(tt):
    erreurs = _avec(_set_mission("temps_trajet", tt))
    assert any("temps_trajet" in e for e in _fatales(erreurs))


def test_temps_trajet_non_entier_avertit():
    erreurs = _avec(_set_mission("temps_trajet", 30.5))
    assert any("temps_trajet" in e for e in _avertissements(erreurs))
    assert _fatales(erreurs) == []


@pytest.mark.parametrize("ref", ["60", "-5", "a,b", "15;45", "15,", "", "1.5"])
def test_reference_minutes_invalide_avertit(ref):
    erreurs = _avec(_set_mission("reference_minutes", ref))
    assert any("reference_minutes" in e for e in _avertissements(erreurs))
    assert _fatales(erreurs) == []


@pytest.mark.parametrize("ref", ["0", "15,45", "5, 35", "00,59"])
def test_reference_minutes_valide_accepte(ref):
    assert _avec(_set_mission("reference_minutes", ref)) == []


def test_reference_minutes_non_chaine_est_fatale():
    erreurs = _avec(_set_mission("reference_minutes", 15))
    assert any("reference_minutes" in e for e in _fatales(erreurs))


@pytest.mark.parametrize("kind", ["passing_points", "passing_points_retour"])
def test_offsets_non_croissants_avertissent(kind):
    pts = [
        {"gare": "C", "time_offset_min": 20, "arret_commercial": False, "duree_arret_min": 0},
        {"gare": "B", "time_offset_min": 10, "arret_commercial": False, "duree_arret_min": 0},
    ]
    erreurs = _avec(_set_mission(kind, pts))
    assert any("non croissant" in e for e in _avertissements(erreurs))
    assert _fatales(erreurs) == []


def test_offsets_egaux_avertissent():
    pts = [
        {"gare": "B", "time_offset_min": 10},
        {"gare": "C", "time_offset_min": 10},
    ]
    erreurs = _avec(_set_mission("passing_points", pts))
    assert any("non croissant" in e for e in _avertissements(erreurs))


def test_offset_manquant_est_fatal():
    erreurs = _avec(_set_mission("passing_points", [{"gare": "B"}]))
    assert any("time_offset_min" in e for e in _fatales(erreurs))
