import re

# (regex, forme développée, insensible à la casse)
_RAW_OHADA_SYNONYMS: tuple[tuple[str, str, bool], ...] = (
    (r"(?:S\.A\.R\.L\.?|SARL)", "société à responsabilité limitée", True),
    (r"(?:S\.A\.S\.U\.?|SASU)", "société par actions simplifiée unipersonnelle", True),
    (r"(?:S\.A\.S\.|SAS)", "société par actions simplifiée", False),
    (r"(?:S\.A\.|SA)", "société anonyme", False),
    (r"(?:S\.N\.C\.|SNC)", "société en nom collectif", False),
    (r"(?:S\.C\.S\.|SCS)", "société en commandite simple", False),
    (r"(?:G\.I\.E\.|GIE)", "groupement d'intérêt économique", False),
    (r"(?:R\.C\.C\.M\.|RCCM)", "registre du commerce et du crédit mobilier", True),
    (r"(?:A\.G\.O\.|AGO)", "assemblée générale ordinaire", False),
    (r"(?:A\.G\.E\.|AGE)", "assemblée générale extraordinaire", False),
    (r"(?:C\.A\.C\.|CAC)", "commissaire aux comptes", False),
    (r"(?:P\.D\.G\.|PDG)", "président-directeur général", False),
    (r"(?:P\.C\.A\.|PCA)", "président du conseil d'administration", False),
    (
        r"AUSCGIE",
        "Acte uniforme relatif au droit des sociétés commerciales "
        "et du groupement d'intérêt économique",
        True,
    ),
    (
        r"AUDCIF",
        "Acte uniforme relatif au droit comptable et à l'information financière",
        True,
    ),
    (
        r"AUPSRVE",
        "Acte uniforme portant organisation des procédures simplifiées "
        "de recouvrement et des voies d'exécution",
        True,
    ),
    (
        r"AUDCG",
        "Acte uniforme portant sur le droit commercial général",
        True,
    ),
    (r"SYSCOHADA", "Système comptable OHADA", True),
)

_COMPILED_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(
            rf"(?<![\w.]){raw}(?!\w)(?!\.[A-Za-z])",
            re.IGNORECASE if ignore_case else 0,
        ),
        expansion,
    )
    for raw, expansion, ignore_case in _RAW_OHADA_SYNONYMS
)


def expand_ohada_query(query: str) -> str:
    """
    Remplace en place les sigles OHADA par leur forme juridique complète
    pour préserver la syntaxe naturelle auprès du Cross-Encoder et aligner BM25.
    Sensible à la casse sur les sigles courts (préserve le possessif « sa »).
    """
    if not query or not query.strip():
        return query

    original_lowered = query.lower()
    expanded = query

    for pattern, replacement in _COMPILED_RULES:
        if replacement.lower() in original_lowered:
            continue
        expanded = pattern.sub(replacement, expanded)

    return expanded
