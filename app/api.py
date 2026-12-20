from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

from core.logistic_regression import LogisticRegression
from pipeline.trainer import Trainer
from pipeline.default_virus_model_builder import DefaultVirusModelBuilder


class PatientData(BaseModel):
    age: float
    temperature: float
    toux: int
    saturation_o2: float
    globules_blancs: float
    crp: float
    maux_de_tete: int
    contact_infecte: int


class ClinicalAPI:

    def __init__(self):
        self.app = FastAPI(title="Diagnostic viral")

        builder = DefaultVirusModelBuilder(
            data_path="data/patient_data.csv",
            model=LogisticRegression()
        )
        self.system = Trainer(builder).train()

        self.app.post("/diagnose")(self.diagnose)

    def diagnose(self, patient: PatientData):
        data = pd.DataFrame([patient.model_dump()])
        result = self.system.diagnose(data)

        return {"diagnostic": result}


clinical_api = ClinicalAPI()
app = clinical_api.app