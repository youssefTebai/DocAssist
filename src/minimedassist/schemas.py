"""Schémas stricts de la sortie du système (Pydantic v2)."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

AVERTISSEMENT = "Aide à la décision — la décision finale revient au médecin."

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SourceRef(_Strict):
    id: NonEmpty
    titre: NonEmpty
    version: NonEmpty


class RedFlag(_Strict):
    signe: NonEmpty
    action: NonEmpty
    regle: NonEmpty


class ExtractedEvidence(_Strict):
    code: NonEmpty
    libelle: NonEmpty
    etat: Literal["presente", "niee"]
    extrait: NonEmpty | None = None


class DifferentialItem(_Strict):
    pathologie: NonEmpty
    probabilite: Probability
    arguments_pour: list[NonEmpty] = Field(default_factory=list)
    arguments_contre: list[NonEmpty] = Field(default_factory=list)
    sources: list[SourceRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _pas_d_argument_sans_source(self):
        if (self.arguments_pour or self.arguments_contre) and not self.sources:
            raise ValueError("Une affirmation sans source est interdite : preuves insuffisantes.")
        return self


class MedAssistOutput(_Strict):
    drapeaux_rouges: list[RedFlag]
    evidences_extraites: list[ExtractedEvidence]
    differentiel: list[DifferentialItem] = Field(max_length=5)
    questions_utiles: list[NonEmpty]
    confiance_globale: Probability
    abstention: bool
    motif_abstention: Literal["hors_domaine", "confiance_faible"] | None = None
    informations_manquantes: list[NonEmpty]
    avertissement: Literal["Aide à la décision — la décision finale revient au médecin."] = (
        AVERTISSEMENT
    )

    @model_validator(mode="after")
    def _coherence(self):
        if self.abstention and not self.informations_manquantes:
            raise ValueError(
                "En cas d'abstention, les informations manquantes doivent être listées."
            )
        if self.motif_abstention and not self.abstention:
            raise ValueError("Un motif d'abstention exige une abstention.")
        probas = [item.probabilite for item in self.differentiel]
        if probas != sorted(probas, reverse=True):
            raise ValueError("Le différentiel doit être trié par probabilité décroissante.")
        return self
