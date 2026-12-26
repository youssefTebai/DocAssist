"""Garde-fou de domaine : le récit parle-t-il de pneumologie ou d'ORL ?

Le différentiel ne connaît que 15 pathologies : il en désigne toujours une, même pour une
douleur urinaire, et sa confiance ne signale pas le hors-domaine. On exige donc au moins un
SIGNE respiratoire ou ORL présent (non nié) dans le texte ; sinon le système s'abstient.
Les antécédents (asthme, tabac) et les signes généraux (douleur, fièvre) ne suffisent pas.
Liste écrite par l'assistant (IA), à relire par un médecin.
"""

import re

from minimedassist.nlp.rules import est_nie, normaliser

_SIGNES = tuple(re.compile(m) for m in (
    r"\btou(?:x|sse\w*)\b",
    r"crachats?|crache|expector\w*|hemopty\w*",
    r"essouffl\w*|dyspnee|souffle court|respir\w*|orthopnee|dort assis|asphyxi\w*",
    r"crise d'asthme|asthme aigu|bronchospasme",
    r"siffl\w*|wheezing|sibilan\w*|stridor|cornage|tirage|cyanos\w*",
    r"inspiration|a l'inspir\w*",
    r"\bnez\b|nasa(?:l|le|ux|les)\b|rhinorrhee|eternu\w*|se mouche|\bmouche\b|sinus",
    r"gorge|odynophagie|deglutition|\baval(?:er|ant)\b|amygdal\w*|angine",
    r"\bvoix\b|dysphonie|enroue\w*|aphon\w*",
    r"oreilles?|otalgie|otorrhee",
))  # fmt: skip


def signes_du_domaine(texte: str) -> list[str]:
    """Signes respiratoires ou ORL présents et non niés, dans l'ordre des motifs."""
    phrases = re.split(r"[.;!?]", normaliser(texte).replace("’", "'"))
    return [
        m.group()
        for motif in _SIGNES
        for phrase in phrases
        for m in motif.finditer(phrase)
        if not est_nie(phrase, m)
    ]
