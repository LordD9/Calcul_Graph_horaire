# -*- coding: utf-8 -*-
"""Un texte du dépôt ne cite pas un fichier qui n'existe plus.

Le défaut s'est répété : ROBUSTESSE_AURAY.md citait `fingerprint_robustesse`,
le skill d'état de session une version de TLA+ que la CI n'utilisait plus.
"""
import re
from pathlib import Path

RACINE = Path(__file__).resolve().parent
EXCLUS = {".git", ".venv", "archive", "__pycache__", ".pytest_cache", ".ruff_cache"}
SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".sh", ".cfg"}
CITATION = re.compile(r"[`(\[]([\w./\-]+\.(?:md|py|yml|yaml|json|sh|tla|cfg))[`)\]]")


def _textes():
    for chemin in RACINE.rglob("*"):
        if chemin.suffix in SUFFIXES and chemin.is_file() and not EXCLUS & set(chemin.relative_to(RACINE).parts):
            yield chemin


def test_chaque_fichier_cite_existe():
    manquants = []
    for chemin in _textes():
        for numero, ligne in enumerate(chemin.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            for cite in CITATION.findall(ligne):
                # Un nom nu sans majuscule (`scenario.json`) est un exemple d'argument, pas une référence.
                if "*" in cite or ("/" not in cite and cite.islower()):
                    continue
                if not ((RACINE / cite).exists() or (chemin.parent / cite).exists()):
                    manquants.append(f"{chemin.relative_to(RACINE)}:{numero} cite {cite}")
    assert not manquants, "Fichiers cités introuvables, corriger ou retirer la référence :\n" + "\n".join(manquants)
