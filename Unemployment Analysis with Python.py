# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
import numpy as np

# Load the unemployment data
data = pd.read_csv("D:/DATA SCIENCE/task 2/Unemployment in India.csv")

# Display the first few rows of the dataset
print(data.head())

# Data Cleaning
# Convert 'Date' column to datetime format
data['Date'] = pd.to_datetime(data['Date'])

# Check for missing values
print(data.isnull().sum())

# Drop rows with missing values
data.dropna(inplace=True)

# Ensure the data types are correct
print(data.dtypes)

# Data Exploration
# Descriptive statistics
print(data.describe())

# Visualize the unemployment rate over time
plt.figure(figsize=(12, 6))
sns.lineplot(data=data, x='Date', y='UnemploymentRate', marker='o')
plt.title('Unemployment Rate Over Time')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.grid()
plt.show()

# Investigate the impact of Covid-19
# Define key dates for Covid-19 impact
covid_start = '2020-03-01'
covid_end = '2021-12-31'

# Create a new column to indicate Covid-19 period
data['CovidPeriod'] = np.where((data['Date'] >= covid_start) & (data['Date'] <= covid_end), 'Covid-19', 'Pre/Post Covid')

# Visualize the unemployment rate during Covid-19
plt.figure(figsize=(12, 6))
sns.lineplot(data=data, x='Date', y='UnemploymentRate', hue='CovidPeriod', marker='o')
plt.title('Unemployment Rate: Pre/Post Covid-19')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')
plt.xticks(rotation=45)
plt.grid()
plt.show()

# Seasonal Decomposition
# Set the Date as index
data.set_index('Date', inplace=True)

# Decompose the time series
decomposition = seasonal_decompose(data['UnemploymentRate'], model='additive', period=12)
decomposition.plot()
plt.show()

# Key Patterns and Insights
# Calculate the average unemployment rate before and during Covid-19
avg_pre_covid = data[data['CovidPeriod'] == 'Pre/Post Covid']['UnemploymentRate'].mean()
avg_covid = data[data['CovidPeriod'] == 'Covid-19']['UnemploymentRate'].mean()

print(f'Average Unemployment Rate Pre/Post Covid: {avg_pre_covid:.2f}%')
print(f'Average Unemployment Rate During Covid: {avg_covid:.2f}%')

# Presenting Insights for Economic and Social Policies
if avg_covid > avg_pre_covid:
    print("The unemployment rate increased during the Covid-19 pandemic, indicating a need for economic stimulus and job support programs.")
else:
    print("The unemployment rate remained stable or decreased during the Covid-19 pandemic, suggesting effective policies were in place.")

# Save the cleaned data for further analysis if needed
data.to_csv('cleaned_unemployment_data.csv', index=True)
