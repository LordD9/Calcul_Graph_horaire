# -*- coding: utf-8 -*-
"""Chaque inter-gare part et finit à l'arrêt : l'énergie de lancement doit être payée."""

from datetime import datetime, timedelta

import pandas as pd

from energy_logic import KWH_PAR_LITRE_GAZOLE, calculer_consommation_trajet, get_default_energy_params

MASSE_T = 50


def _gares(n_arrets):
    pas = 10.0 / n_arrets
    return pd.DataFrame({
        "gare": [f"G{i}" for i in range(n_arrets + 1)],
        "distance": [i * pas for i in range(n_arrets + 1)],
        "electrification": ["F"] * (n_arrets + 1),
        "rampe_section_a_venir": [0.0] * (n_arrets + 1),
    })


def _trajets(n_arrets, duree_totale_min=8):
    t0 = datetime(2026, 1, 1, 8, 0)
    pas = timedelta(minutes=duree_totale_min) / n_arrets
    return [
        {"start": t0 + i * pas, "end": t0 + (i + 1) * pas, "origine": f"G{i}", "terminus": f"G{i + 1}", "mission": "G0 → Gn"}
        for i in range(n_arrets)
    ]


def _run(type_mat, n_arrets=1, **overrides):
    p = get_default_energy_params()
    p.update(masse_tonne=MASSE_T, facteur_aux_kwh_h=0.0, davis_A_N_t=0.0, davis_B_N_t_kph=0.0, davis_C_N_t_kph2=0.0)
    p.update(overrides)
    mission = {"origine": "G0", "terminus": f"G{n_arrets}", "type_materiel": type_mat}
    return calculer_consommation_trajet(_trajets(n_arrets), mission, _gares(n_arrets), p)


def test_sans_resistance_le_lancement_coute_quand_meme_du_carburant():
    r = _run("diesel")
    assert r["total_conso_thermique_kwh"] > 0
    assert r["total_litres_diesel"] > 0


def test_energie_de_lancement_egale_demi_m_v2_sur_rendement():
    r = _run("diesel", rendement_thermique_pct=50)
    e_roue_kwh = r["total_conso_thermique_kwh"] * 0.5
    v_pic_ms = (2 * e_roue_kwh * 3.6e6 / (MASSE_T * 1000)) ** 0.5
    v_moyenne_ms = 10_000 / (8 * 60)
    assert v_moyenne_ms < v_pic_ms < 2 * v_moyenne_ms
    assert abs(r["total_litres_diesel"] - r["total_conso_thermique_kwh"] / KWH_PAR_LITRE_GAZOLE) < 1e-9


def test_plus_d_arrets_sur_la_meme_distance_coute_plus():
    un = _run("diesel", n_arrets=1)
    cinq = _run("diesel", n_arrets=5)
    assert cinq["total_conso_thermique_kwh"] > un["total_conso_thermique_kwh"]


def test_freinage_recupere_l_energie_cinetique_en_electrique():
    r = _run("batterie", recuperation_pct=100, rendement_electrique_pct=100)
    assert r["total_recup_kwh"] > 0
    assert abs(r["total_recup_kwh"] - r["total_conso_electrique_kwh"]) < 1e-6
