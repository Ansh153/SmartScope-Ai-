import pickle
import numpy as np

model = pickle.load(open("models/model.pkl", "rb"))

sample = np.array([[5, 85, 72]])

prediction = model.predict(sample)

print("Prediction:", prediction)