import pandas as pd

#joblib is used to save model automatically in model.pkl file 
import joblib
from sklearn.linear_model import LinearRegression


df = pd.read_csv("data.csv")

x = df[["hours"]]
y = df[["marks"]]

model = LinearRegression()

model.fit(x,y)
joblib.dump(model,"model.pkl")

print("model Trained Successfully!")