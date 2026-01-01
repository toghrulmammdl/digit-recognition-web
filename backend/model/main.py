import tensorflow as tf
import numpy as np

from load_data import load_data
from model import build_model
from preprocess import preprocess_ds

def main():
    x_train, y_train, x_test, y_test = load_data()
    
    x_train = preprocess_ds(x_train)
    x_test = preprocess_ds(x_test)
    
    model = build_model()
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

    model.fit(x_train, y_train, epochs=5, batch_size=128, validation_split=0.2)
    
    model.save("Number_detector_model.h5")

if __name__ == "__main__":
    main()