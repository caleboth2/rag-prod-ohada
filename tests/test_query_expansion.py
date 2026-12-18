from src.retrieval.query_expansion import expand_ohada_query


def test_expands_sarl_in_place_and_dotted_variants() -> None:
    q = "Quel est le capital minimum d'une SARL dans l'espace OHADA ?"
    expected = (
        "Quel est le capital minimum d'une société à responsabilité limitée "
        "dans l'espace OHADA ?"
    )
    assert expand_ohada_query(q) == expected
    assert expand_ohada_query(expected) == expected

    dotted = expand_ohada_query("Quelles sont les règles d'une S.A.R.L. ?")
    assert dotted == "Quelles sont les règles d'une société à responsabilité limitée ?"


def test_sa_is_case_sensitive_preserves_period_and_ignores_possessive_and_usa() -> None:
    possessive = "Une société peut-elle modifier sa dénomination sociale ?"
    assert expand_ohada_query(possessive) == possessive

    usa = "Quelle fiscalité pour une filiale aux U.S.A. ?"
    assert expand_ohada_query(usa) == usa

    assert expand_ohada_query("Capital d'une SA.") == "Capital d'une société anonyme."


def test_sas_and_sasu_both_expand_without_collision() -> None:
    only_sasu = expand_ohada_query("Comment créer une SASU ?")
    assert only_sasu == "Comment créer une société par actions simplifiée unipersonnelle ?"

    both = expand_ohada_query("Différence entre une SAS et une SASU ?")
    assert both == (
        "Différence entre une société par actions simplifiée "
        "et une société par actions simplifiée unipersonnelle ?"
    )
