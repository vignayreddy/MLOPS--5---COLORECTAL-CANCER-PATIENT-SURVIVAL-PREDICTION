import os 
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score
from  src.logger import get_logger
from src.custom_exception import CustomException

import mlflow
import mlflow.sklearn


logger = get_logger(__name__)

class ModelTraining:
    def __init__(self,processed_data_path = "artifacts/processed"):
        self.processed_data_path = processed_data_path
        self.model_dir = "artifacts/models"
        os.makedirs(self.model_dir,exist_ok=True)

        logger.info("Model Training Initialization....")
    
    def load_data(self):
        try:
            self.xtrain = joblib.load(os.path.join(self.processed_data_path,"xtrain.pkl"))
            self.xtest = joblib.load(os.path.join(self.processed_data_path,"xtest.pkl"))
            self.ytrain = joblib.load(os.path.join(self.processed_data_path,"ytrain.pkl"))
            self.ytest = joblib.load(os.path.join(self.processed_data_path,"ytest.pkl"))

            logger.info("Data Loaded for Model")

        except Exception as e:
            logger.error(f"Error while loading data for model {e} ")
            raise CustomException("Failed to load data for model....")
        
    
    def train_model(self):
        try:
            self.model = GradientBoostingClassifier(n_estimators=100,learning_rate=0.1,max_depth=3,random_state=42)
            self.model.fit(self.xtrain,self.ytrain)

            joblib.dump(self.model,os.path.join(self.model_dir,"model.pkl"))

            logger.info("Model trained and saved successfully..")
        except Exception as e:
            logger.error(f"Error while training the  model {e} ")
            raise CustomException("Failed to train the  model....")
        
    def evaluate_model(self):

        try:

            ypred = self.model.predict(self.xtest)
            yproba = self.model.predict_proba(self.xtest)[:,1] if len(self.ytest.unique())==2 else None

            accuracy =  accuracy_score(self.ytest,ypred)
            precision = precision_score(self.ytest,ypred,average="weighted")
            recall = recall_score(self.ytest,ypred,average="weighted")
            f1 = f1_score(self.ytest,ypred,average="weighted")

            logger.info(f"Accuracy : {accuracy} ; Precision : {precision} ; Recall : {recall} , F1:{f1} ")

            mlflow.log_metric("accuracy ",accuracy)
            mlflow.log_metric("precision ",precision)
            mlflow.log_metric("Recall Score ",recall)
            mlflow.log_metric("F1 Score ",f1)


            roc_auc = roc_auc_score(self.ytest,yproba)
            mlflow.log_metric("ROC_AUC ",roc_auc)


            logger.info(f"ROC-AUC Score : {roc_auc}")

        except Exception as e:
            logger.error(f"Error while evaluating  the  model {e} ")
            raise CustomException("Failed to evaluate the  model....")
  
    def run(self):
        self.load_data()
        self.train_model()
        self.evaluate_model()

if __name__=="__main__":
    with mlflow.start_run():
        trainer = ModelTraining()
        trainer.run()

