from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from core.dataset import Dataset
from core.logistic_regression import LogisticRegression
from pipeline.virus_diagnosis_system import VirusDiagnosisSystem
from pipeline.virus_model_builder import VirusModelBuilder
from utils.preprocessing import Preprocessing


class DefaultVirusModelBuilder(VirusModelBuilder):
    """Builder concret : construit un VirusDiagnosisSystem.

    Le modèle (LogisticRegression, NeuralNetwork, ...) est injecté,
    ce qui permet de changer d'algorithme sans toucher au reste.
    """

    def __init__(self, data_path, model=None, test_size=0.25, random_state=42):
        self.data_path = data_path
        self._model = model if model is not None else LogisticRegression()
        self.test_size = test_size
        self.random_state = random_state
        self.reset()

    def reset(self):
        """Remet le builder à zéro pour construire un nouveau système."""
        self._X = self._y = None
        self._X_train = self._X_test = None
        self._y_train = self._y_test = None
        self._scaler = None
        self._train_dataset = None
        self._model_ready = False
        self._trained = False
        return self

    def _require(self, condition, message):
        if not condition:
            raise RuntimeError(message)

    # ---- Étapes de construction ----
    def load_data(self):
        self._X, self._y = Preprocessing(self.data_path).load_data()
        return self

    def split_data(self):
        self._require(self._X is not None, "Appelez load_data() avant split_data().")
        self._X_train, self._X_test, self._y_train, self._y_test = (
            train_test_split(
                self._X,
                self._y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=self._y,
            )
        )
        return self

    def scale_features(self):
        self._require(self._X_train is not None, "Appelez split_data() avant scale_features().")
        self._scaler = StandardScaler()
        X_train = self._scaler.fit_transform(self._X_train)
        self._X_test = self._scaler.transform(self._X_test)
        self._train_dataset = Dataset(X_train, self._y_train)
        return self

    def build_model(self):
        self._model_ready = self._model is not None
        self._require(self._model_ready, "Aucun modèle fourni.")
        return self

    def train_model(self):
        self._require(self._train_dataset is not None, "Appelez scale_features() avant train_model().")
        self._require(self._model_ready, "Appelez build_model() avant train_model().")
        X_train, y_train = self._train_dataset.get_data()
        self._model.fit(X_train, y_train)
        self._trained = True
        return self

    def build(self):
        self._require(self._trained, "Appelez train_model() avant build().")
        system = VirusDiagnosisSystem(
            model=self._model,
            scaler=self._scaler,
            X_test=self._X_test,
            y_test=self._y_test,
        )
        return system
