from core.logistic_regression import LogisticRegression
from pipeline.trainer import Trainer
from pipeline.default_virus_model_builder import DefaultVirusModelBuilder
from app.interface_clinique import ClinicalInterface


class DiagnosticApplication:

    def __init__(self):
        builder = DefaultVirusModelBuilder(
            data_path="data/patient_data.csv",
            model=LogisticRegression(),
        )
        self.trainer = Trainer(builder)

    def run(self):
        # 1. Construire et entraîner le système complet
        print("\n=== Entraînement du modèle ===")
        system = self.trainer.train()
        print("Entraînement terminé.")

        # 2. Évaluer le modèle
        print("\n=== Évaluation du modèle ===")
        system.evaluate()

        # 3. Lancer l'interface clinique
        ClinicalInterface(system).run()


if __name__ == "__main__":
    application = DiagnosticApplication()
    application.run()
