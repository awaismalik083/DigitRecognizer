import * as tf from '@tensorflow/tfjs-node';

model = tf.keras.models.load_model("Model/digit_model.keras")

print("Model loaded successfully!")