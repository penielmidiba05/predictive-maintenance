from pydantic import BaseModel, ConfigDict, Field, model_validator


class CycleRecord(BaseModel):
    """Mesures d'un moteur à un cycle donné (les 14 capteurs utilisés par le modèle)."""

    cycle: int = Field(..., ge=1, description="Numéro du cycle (1 = premier cycle)")
    s_2: float
    s_3: float
    s_4: float
    s_7: float
    s_8: float
    s_9: float
    s_11: float
    s_12: float
    s_13: float
    s_14: float
    s_15: float
    s_17: float
    s_20: float
    s_21: float


class PredictRequest(BaseModel):
    """Historique récent d'un moteur, envoyé pour obtenir une prédiction."""

    unit_id: int = Field(..., ge=1, description="Identifiant du moteur")
    cycles: list[CycleRecord] = Field(..., min_length=1, max_length=1000)

    @model_validator(mode="after")
    def cycles_are_unique(self) -> "PredictRequest":
        numbers = [c.cycle for c in self.cycles]
        if len(numbers) != len(set(numbers)):
            raise ValueError("chaque numéro de cycle doit apparaître une seule fois")
        return self


class PredictResponse(BaseModel):
    """Prédiction pour le dernier cycle envoyé."""

    model_config = ConfigDict(protected_namespaces=())

    unit_id: int
    last_cycle: int
    probability: float = Field(..., ge=0, le=1)
    alert: bool
    threshold: float
    horizon: int
    model_version: str


class ModelInfo(BaseModel):
    """Informations sur le modèle chargé."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_version: str
    threshold: float
    horizon: int
    windows: list[int]
    n_features: int
    min_cycles: int
