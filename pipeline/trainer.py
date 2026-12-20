from pipeline.virus_model_builder import VirusModelBuilder


class Trainer:
    """Directeur du pattern Builder : orchestre l'ordre des étapes.

    Il ne connaît plus les détails (split, scaling, modèle) :
    il délègue tout au VirusModelBuilder fourni.
    """

    def __init__(self, builder: VirusModelBuilder):
        self.builder = builder

    def train(self):
        return (
            self.builder
            .load_data()
            .split_data()
            .scale_features()
            .build_model()
            .train_model()
            .build()
        )
