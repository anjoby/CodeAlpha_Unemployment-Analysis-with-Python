import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose

file_path = "D:/DATA SCIENCE/task 2/Unemployment in India.csv"
data = pd.read_csv(file_path)

data.columns = data.columns.str.strip()

print("Columns:", data.columns.tolist())
print("\nFirst rows:\n", data.head())

if "Estimated Unemployment Rate (%)" in data.columns:
    data.rename(columns={"Estimated Unemployment Rate (%)": "UnemploymentRate"}, inplace=True)

if "Date" in data.columns:
    data["Date"] = pd.to_datetime(data["Date"])
elif "Month" in data.columns:
    data.rename(columns={"Month": "Date"}, inplace=True)
    data["Date"] = pd.to_datetime(data["Date"])
else:
    raise Exception("No Date column found!")

print("\nMissing values:\n", data.isnull().sum())
data.dropna(inplace=True)

print("\nData types:\n", data.dtypes)
print("\nStats summary:\n", data.describe())

plt.figure(figsize=(12,6))
sns.lineplot(x="Date", y="UnemploymentRate", data=data, marker="o")
plt.title("Unemployment Rate Over Time")
plt.xticks(rotation=45)
plt.grid(True)
plt.show()

covid_start = "2020-03-01"
covid_end = "2021-12-31"

data["CovidPeriod"] = np.where(
    (data["Date"] >= covid_start) & (data["Date"] <= covid_end),
    "Covid-19",
    "Pre/Post Covid"
)

plt.figure(figsize=(12,6))
sns.lineplot(x="Date", y="UnemploymentRate", data=data, hue="CovidPeriod", marker="o")
plt.title("Unemployment Rate: Pre/Post Covid")
plt.xticks(rotation=45)
plt.grid(True)
plt.show()

data.set_index("Date", inplace=True)

decomp = seasonal_decompose(data["UnemploymentRate"], model="additive", period=12)
decomp.plot()
plt.show()

avg_pre = data[data["CovidPeriod"] == "Pre/Post Covid"]["UnemploymentRate"].mean()
avg_covid = data[data["CovidPeriod"] == "Covid-19"]["UnemploymentRate"].mean()

print("\nAverage Unemployment Pre/Post Covid:", round(avg_pre,2))
print("Average Unemployment During Covid:", round(avg_covid,2))

if avg_covid > avg_pre:
    print("Unemployment went up during Covid.")
else:
    print("Unemployment did not rise during Covid.")

data.to_csv("cleaned_unemployment_data.csv", index=True)
print("\nSaved cleaned data as 'cleaned_unemployment_data.csv'")
