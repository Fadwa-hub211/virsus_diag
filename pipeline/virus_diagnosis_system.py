from pipeline.evaluator import Evaluator
from pipeline.predictor import ClinicalPredictor


class VirusDiagnosisSystem:
    """Produit final du Builder : un système de diagnostic prêt à l'emploi.

    Il regroupe tous les composants construits étape par étape
    (modèle entraîné, scaler, jeu de test) et expose une API simple.
    """

    def __init__(self, model, scaler, X_test, y_test):
        self.model = model
        self.scaler = scaler
        self.X_test = X_test
        self.y_test = y_test
        self._evaluator = Evaluator()
        self._predictor = ClinicalPredictor(model=model, scaler=scaler)

    def evaluate(self):
        """Évalue le modèle sur le jeu de test et retourne les scores."""
        return self._evaluator.evaluate(self.model, self.X_test, self.y_test)

    def diagnose(self, patient_data):
        """Retourne « Infecté » ou « Sain » pour un patient (DataFrame)."""
        return self._predictor.diagnose(patient_data)
