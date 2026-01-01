import numpy as np

def preprocess_ds(x):
    x = x.astype(np.float32) / 255.0
    x = np.expand_dims(x, axis=-1)
    return x