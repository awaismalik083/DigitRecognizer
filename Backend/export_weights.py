import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("Model/model.keras")
dense = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]

arrs = {}
for i, l in enumerate(dense):
    w, b = l.get_weights()
    arrs[f"W{i}"], arrs[f"b{i}"] = w, b
    print(l.name, "activation:", l.get_config()["activation"])
np.savez("Model/weights.npz", **arrs)

# verify that NumPy gives the same answer as Keras
def forward(x):
    h = x.reshape(len(x), -1)
    h = np.maximum(h @ arrs["W0"] + arrs["b0"], 0)
    h = np.maximum(h @ arrs["W1"] + arrs["b1"], 0)
    z = h @ arrs["W2"] + arrs["b2"]
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

x = (np.random.rand(5, 28, 28) * 255).astype("float32")
print("Match:", np.allclose(model.predict(x, verbose=0), forward(x), atol=1e-4))