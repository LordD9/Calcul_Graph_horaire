# -*- coding: utf-8 -*-
"""Points de passage sans arrêt et plafond de vitesse du matériel."""

from datetime import datetime, timedelta

import pandas as pd

from energy_logic import calculer_consommation_trajet, get_default_energy_params

T0 = datetime(2026, 1, 1, 8, 0)


def _gares():
    return pd.DataFrame({
        "gare": ["A", "P", "B"],
        "distance": [0.0, 5.0, 10.0],
        "electrification": ["F", "F", "F"],
        "rampe_section_a_venir": [0.0, 0.0, 0.0],
    })


def _params(**overrides):
    p = get_default_energy_params()
    p.update(facteur_aux_kwh_h=0.0, davis_A_N_t=0.0, davis_B_N_t_kph=0.0, davis_C_N_t_kph2=0.0)
    p.update(overrides)
    return p


def _seg(o, t, debut_min, fin_min):
    return {"start": T0 + timedelta(minutes=debut_min), "end": T0 + timedelta(minutes=fin_min),
            "origine": o, "terminus": t, "mission": "A → B"}


def _run(trajets, **overrides):
    mission = {"origine": "A", "terminus": "B", "type_materiel": "diesel"}
    return calculer_consommation_trajet(trajets, mission, _gares(), _params(**overrides))


def test_point_de_passage_ne_relance_pas_le_train():
    direct = _run([_seg("A", "B", 0, 8)])
    via_passage = _run([_seg("A", "P", 0, 4), _seg("P", "B", 4, 8)])
    arret_en_p = _run([_seg("A", "P", 0, 4), _seg("P", "P", 4, 5), _seg("P", "B", 5, 9)])
    assert via_passage["total_conso_thermique_kwh"] < arret_en_p["total_conso_thermique_kwh"]
    assert via_passage["total_conso_thermique_kwh"] <= direct["total_conso_thermique_kwh"] * 1.05


def test_demi_tour_au_point_est_un_arret():
    aller_retour = _run([_seg("A", "P", 0, 4), _seg("P", "A", 4, 8)])
    deux_lancements = 2 * _run([_seg("A", "P", 0, 4)])["total_conso_thermique_kwh"]
    assert abs(aller_retour["total_conso_thermique_kwh"] - deux_lancements) < 1e-6


def test_horaire_intenable_plafonne_a_v_max_et_alerte():
    trajets = [_seg("A", "P", 0, 2)]
    r120 = _run(trajets, v_max_kph=120)
    r160 = _run(trajets, v_max_kph=160)
    assert r120["total_conso_thermique_kwh"] < r160["total_conso_thermique_kwh"]
    assert len(r120["alertes_horaire"]) == 1
    assert "A → P" in r120["alertes_horaire"][0]
    assert r120["erreurs"] == []


def test_horaire_tenable_sans_alerte():
    assert _run([_seg("A", "B", 0, 10)])["alertes_horaire"] == []


def test_v_max_par_defaut_140():
    assert get_default_energy_params()["v_max_kph"] == 140
