from abc import ABC, abstractmethod


class VirusModelBuilder(ABC):
    """Interface du Builder : construit étape par étape un modèle complet.

    Ordre attendu des étapes :
        load_data -> split_data -> scale_features -> build_model
        -> train_model -> build
    Chaque étape retourne ``self`` pour permettre le chaînage.
    """

    @abstractmethod
    def load_data(self):
        """Étape 1 : charger les données patients."""

    @abstractmethod
    def split_data(self):
        """Étape 2 : séparer en jeux d'entraînement et de test."""

    @abstractmethod
    def scale_features(self):
        """Étape 3 : normaliser les caractéristiques."""

    @abstractmethod
    def build_model(self):
        """Étape 4 : préparer le modèle de Machine Learning."""

    @abstractmethod
    def train_model(self):
        """Étape 5 : entraîner le modèle."""

    @abstractmethod
    def build(self):
        """Retourne le VirusDiagnosisSystem final."""
