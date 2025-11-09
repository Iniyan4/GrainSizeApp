# src/predictor_tflite.py
import numpy as np
import tensorflow as tf
from src.utils import load_and_preprocess_image

class TFLiteGrainSizePredictor:
    def __init__(self, model_path="model/beach_model.tflite"):
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()

    def predict(self, image_path):
        img = load_and_preprocess_image(image_path)
        input_index = self.input_details[0]['index']
        output_index = self.output_details[0]['index']

        self.interpreter.set_tensor(input_index, img)
        self.interpreter.invoke()
        output = self.interpreter.get_tensor(output_index)
        return float(output[0][0])
