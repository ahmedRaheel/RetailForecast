import os
import joblib
import tensorflow as tf

class ModelManager:

    MODEL_DIR = "models"
    MODEL_PATH = os.path.join(
        MODEL_DIR,
        "retail_forecast.keras"
    )

    PREPROCESSOR_PATH = os.path.join(
        MODEL_DIR,
        "preprocessor.pkl"
    )

    @staticmethod
    def save_model(model):

        os.makedirs(
            ModelManager.MODEL_DIR,
            exist_ok=True
        )

        model.save(
            ModelManager.MODEL_PATH
        )
    @staticmethod
    def load_model():

        return tf.keras.models.load_model(
            ModelManager.MODEL_PATH
        )
    @staticmethod
    def load_preprocessor():

       return joblib.load( ModelManager.PREPROCESSOR_PATH)

    @staticmethod
    def save_preprocessor(preprocessor):
      os.makedirs(
        ModelManager.MODEL_DIR,
        exist_ok=True
       )

      joblib.dump(
           preprocessor,
           ModelManager.PREPROCESSOR_PATH
       )