import os 
import joblib
import pandas as pd
import numpy as np
from src.custom_exception import CustomException
from src.logger import get_logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.feature_selection import chi2,SelectKBest


logger = get_logger(__name__)


class DataProcessing:
    def __init__(self,input_path,output_path):
        self.input_path = input_path
        self.output_path = output_path
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.df = None
        self.x = None 
        self.y = None
        self.selected_features = []
    
        os.makedirs(output_path,exist_ok=True)
        logger.info("Data Processing Initialized")  
    def load_data(self):
        try:
            self.df = pd.read_csv(self.input_path)
            logger.info("Data Loaded Successfully.....")
        except Exception as e:
            logger.error(f"Error while loading the data... {e}")
            raise  CustomException("Failed to load Data")
    def preprocess_data(self):
        try:
            self.df = self.df.drop(columns=["Patient_ID"])
            self.x = self.df.drop(columns=["Survival_Prediction"])
            self.y = self.df["Survival_Prediction"]
            self.categorical_cols = self.x.select_dtypes(include=["object"]).columns

            for col in self.categorical_cols:
                le = LabelEncoder()
                self.x[col]=le.fit_transform(self.x[col])
                self.label_encoders[col] = le
            logger.info("Basic Processing Done")
        
        except Exception as e:
            logger.error(f"Error while preprocessing the data... {e}")
            raise  CustomException("Failed to preprocess  Data")
        
    def feature_selection(self):
        try:
            xtrain,_,ytrain,_ = train_test_split(self.x,self.y,random_state=42,test_size=0.2)
            xcat = xtrain.select_dtypes(include=["int64","float64"])
            chi2selector = SelectKBest(score_func=chi2,k="all")
            chi2selector.fit(xcat,ytrain)

            chi2_scores = pd.DataFrame({
                            "Feature": xcat.columns,
                            "Chi2 Score": chi2selector.scores_
                        }).sort_values(by="Chi2 Score", ascending=False)
            self.selected_features = chi2_scores.head(5)["Feature"].tolist()

            logger.info(f"Selected Features are : {self.selected_features}")
            self.x = self.x[self.selected_features]

            logger.info("Feature selected done.....")

        except Exception as e:
            logger.error(f"Error while feature selection ... {e}")
            raise  CustomException("Failed to feature selection Data")
        


    def split_and_scale_data(self):
        try:
            xtrain,xtest,ytrain,ytest  = train_test_split(self.x,self.y,stratify=self.y,random_state=42,test_size=0.2)
            xtrain = self.scaler.fit_transform(xtrain)
            xtest = self.scaler.transform(xtest)
            logger.info("Splitting And Scaling Done...")
            return xtrain,xtest,ytrain,ytest
        except Exception as e:
            logger.error(f"Error while Splitting and scaling the data... {e}")
            raise  CustomException("Failed to split and scale the   Data")
    

    def save_data_and_scaler(self,xtrain,xtest,ytrain,ytest):
        try:
            joblib.dump(xtrain,os.path.join(self.output_path,"xtrain.pkl"))
            joblib.dump(xtest,os.path.join(self.output_path,"xtest.pkl"))
            joblib.dump(ytrain,os.path.join(self.output_path,"ytrain.pkl"))
            joblib.dump(ytest,os.path.join(self.output_path,"ytest.pkl"))

            joblib.dump(self.scaler,os.path.join(self.output_path,"scaler.pkl"))

            logger.info("All the saving part is Done.....")

        except Exception as e:
            logger.error(f"Error while Saving the data... {e}")
            raise  CustomException("Failed to save the Data")
    def run(self):
        self.load_data()
        self.preprocess_data()
        self.feature_selection()
        xtrain,xtest,ytrain,ytest = self.split_and_scale_data()
        self.save_data_and_scaler(xtrain,xtest,ytrain,ytest)


        logger.info("Data Processing Pipeline Executed Successfully...")

if __name__=="__main__":
    input_path = "artifacts/raw/data.csv"
    output_path = "artifacts/processed"

    processor = DataProcessing(input_path,output_path)
    processor.run()