import streamlit as st
import torch
import torch.nn as nn
import pickle
import numpy as np

class HousePriceModel(nn.Module):
    def __init__(self):
        super(HousePriceModel, self).__init__()
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


@st.cache_resource
def load_model_and_scaler():
    model = HousePriceModel()
    model.load_state_dict(torch.load("model.pth"))
    model.eval()
    
    with open("scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    
    return model, scaler


model, scaler = load_model_and_scaler()


st.title(" House Price Prediction Model System")
st.markdown("Please Enter the property details to predict the house price")

column_1, column_2 = st.columns(2)

with column_1:
    med_inc = st.number_input("The Median Income (in $10K dollars)", min_value=0.0, value=3.0, step=0.1)

with column_2:
    average_rooms = st.number_input("The number of Average Rooms", min_value=0.0, value=5.0, step=0.1)

if st.button("Predict Price Button", use_container_width=True):
    
    in_data = np.array([[med_inc, average_rooms]])
    in_norma = scaler.transform(in_data)
    
   
    input_tensor = torch.FloatTensor(in_norma)
    with torch.no_grad():
        prediction = model(input_tensor).item()
    
    
    st.markdown("---")
    column_1, column_2 = st.columns(2)
    
    with column_1:
        st.success(f"the Estimated Price is (indollars): ${prediction*1000:.2f}**")
    
    with column_2:
        st.metric("the Price (in $1000 dollars)", f"${prediction:.2f}")
