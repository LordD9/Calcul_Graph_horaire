# -*- coding: utf-8 -*-
"""Choisir un preset remplit la masse et les coefficients de Davis du matériel."""
import presets_materiel
from test_etat_session import _app, _chronologie

def test_preset_converti_par_tonne_comme_le_tableur():
    assert presets_materiel.valeurs_preset("batterie", "Bicaisse") == {
        "masse_tonne": 110, "davis_A_N_t": 10.0, "davis_B_N_t_kph": 0.1, "davis_C_N_t_kph2": 0.0027,
    }
    assert presets_materiel.valeurs_preset("diesel", "Monocaisse léger")["davis_A_N_t"] == 17.5


def test_chaque_energie_a_les_cinq_materiels():
    for mat in ("diesel", "electrique", "bimode", "batterie"):
        assert presets_materiel.noms_presets(mat) == [
            "Personnalisé", "Monocaisse léger", "Monocaisse", "Bicaisse", "Tricaisse", "Quadricaisse",
        ]


def test_choisir_un_preset_remplit_les_champs_et_les_parametres():
    app = _app(_chronologie(8)).run()
    assert not app.exception
    assert app.selectbox(key="preset_diesel").value == "Personnalisé"

    app.selectbox(key="preset_diesel").select("Tricaisse").run()

    assert not app.exception
    assert app.number_input(key="masse_diesel").value == 130
    assert app.number_input(key="f_davis_a_diesel").value == 9.23
    params = app.session_state["energy_params"]["diesel"]
    assert (params["masse_tonne"], params["davis_C_N_t_kph2"]) == (130, 0.0027)
    assert app.selectbox(key="preset_diesel").value == "Tricaisse"
    assert params["accel_ms2"] == 1.0


def test_modifier_une_valeur_repasse_en_personnalise():
    app = _app(_chronologie(8)).run()
    app.selectbox(key="preset_diesel").select("Bicaisse").run()

    app.number_input(key="masse_diesel").set_value(120).run()

    assert not app.exception
    assert app.selectbox(key="preset_diesel").value == "Personnalisé"
    assert app.session_state["energy_params"]["diesel"]["davis_A_N_t"] == 10.0
