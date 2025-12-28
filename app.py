import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pandas_datareader as data
import yfinance as yf
import streamlit as st
from keras import models
from keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import sys
sys.stdout.reconfigure(encoding='utf-8')


# Set up date range
start = "2010-01-01"
end = "2025-04-20"

st.title("Stock Trend Prediction")

# Get user input for stock ticker
user_input = st.text_input("Enter Stock Ticker", "AAPL")



# Download stock data
df = yf.download(user_input, start=start, end=end)
if df.empty:
    st.error(f"Failed to load data for ticker {user_input}. Please check the ticker symbol.")
    st.stop()
# Display data
st.subheader("Data from 2010-2025")
st.write(df.describe())

# Visualization of closing price
st.subheader(f'Closing Price of {user_input}')
fig = plt.figure(figsize=(12, 6))
plt.plot(df['Close'])
plt.title(f'Closing Price of {user_input}')
plt.xlabel("Date")
plt.ylabel("Closing Price")
plt.grid(True)
st.pyplot(fig)

# Visualization of closing price with 100-day moving average
st.subheader(f'Closing Price of {user_input} with 100MA')
ma100 = df['Close'].rolling(window=100).mean()
fig = plt.figure(figsize=(12, 6))
plt.plot(df['Close'], label='Closing Price')
plt.plot(ma100, label='100-day MA', color='red')
plt.title(f'Closing Price of {user_input} with 100MA')
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
st.pyplot(fig)


# Visualization of closing price with 100-day and 200-day moving averages
st.subheader(f'Closing Price of {user_input} with 100 & 200MA')
ma100 = df['Close'].rolling(window=100).mean()
ma200 = df['Close'].rolling(window=200).mean()
fig = plt.figure(figsize=(12, 6))
plt.plot(df['Close'], label='Closing Price', color='blue')
plt.plot(ma100, label='100-day MA', color='red')
plt.plot(ma200, label='200-day MA', color='green')
plt.title(f'Closing Price of {user_input} with 100 & 200MA')
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
st.pyplot(fig)


# Splitting data into training and testing
data_training = pd.DataFrame(df['Close'][:int(len(df)*0.70)])
data_testing = pd.DataFrame(df['Close'][int(len(df)*0.70):])

# Prepare training data
x_train = []
y_train = []
for i in range(100, len(data_training)):
    x_train.append(data_training.iloc[i-100:i].values)
    y_train.append(data_training.iloc[i].values)

x_train, y_train = np.array(x_train), np.array(y_train)

# Scaling
scaler = MinMaxScaler(feature_range=(0, 1))
data_training_array = scaler.fit_transform(data_training)

# Load model

import os
from keras.models import load_model

model_path = r"C:\Users\ritik\Desktop\pbl\keras.model.h5"

if os.path.exists(model_path):
    xmodel = load_model(model_path)
else:
    st.error(f"Error: Model file not found at {model_path}")
    st.stop()


# Prepare testing data
past_100_days = data_training.tail(100)
final_df = pd.concat([past_100_days, data_testing], ignore_index=True)
input_data = scaler.transform(final_df)

x_test = []
y_test = []
for i in range(100, len(input_data)):
    x_test.append(input_data[i-100:i])
    y_test.append(input_data[i, 0])

x_test, y_test = np.array(x_test), np.array(y_test)

# Predicting
y_predicted = xmodel.predict(x_test)

# Rescaling predictions and actual values
scaler = scaler.scale_
scale_factor = 1 / scaler[0]
y_predicted = y_predicted * scale_factor
y_test = y_test * scale_factor    