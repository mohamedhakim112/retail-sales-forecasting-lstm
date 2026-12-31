import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Milestone_1")
os.makedirs(DATA_DIR, exist_ok=True)
df = pd.read_csv(os.path.join(DATA_DIR, "data.csv"))
#df.head()
#df.shape
#df.columns
#df.info()
#df.describe()
print("="*50)
print("First 5 Rows")
print(df.head())

print("="*50)
print("Dataset Shape")
print(df.shape)
#(45309697, 23)

print("="*50)
print("Dataset Information")
print(df.info())

print("="*50)
print("Summary Statistics")
print(df.describe())

print("="*50)
print("Columns")
print(df.columns)
#------------------
print("="*50)
print("Missing Values")
print(df.isnull().sum())
#there is no missing values in the dataset

print("="*50)
print("Duplicate Rows:", df.duplicated().sum())
#there is no duplicate rows in the dataset

print("="*50)
print("Invalid Prices")

print(df[df["sell_price"] == -1].shape)

df = df[df["sell_price"] != -1]


df["quarter"] = ((df["month"]-1)//3)+1

df["week_of_month"] = ((df["day"]-1)//7)+1

#EDA: Exploratory Data Analysis
sample = df.sample(min(len(df), 100000), random_state=42)
#--------------------------------------
#Sales Distribution
plt.figure(figsize=(10,5))

sns.histplot(sample["sales"],bins=100,kde=True)

plt.title("Sales Distribution")

plt.show()
#"Sales values are heavily right-skewed, with most records showing low sales (0-3 units) and a long tail of rare high-sales outliers.
#This suggests log transformation may help before modeling, and indicates intermittent/low demand for most products."

#_________________________________
#Sales Outliers
plt.figure(figsize=(10,5))

sns.boxplot(x=sample["sales"])

plt.title("Sales Boxplot")

plt.show()
#Since the sales distribution is highly right-skewed,
# log transformation can be considered in the modeling stage to reduce skewness and improve model performance.

#Boxplot Analysis:
#The boxplot shows that most sales values are concentrated near zero,
# while a large number of higher sales values appear as statistical outliers according to the IQR method.
# These observations are likely genuine demand spikes caused by promotions,
# holidays, or popular products rather than data errors.
# Therefore, the outliers were retained to preserve valuable information for the forecasting model.
# A log transformation may be applied in the modeling stage to reduce skewness.


#____________________________
#Sales by Month
monthly = sample.groupby("month")["sales"].mean()

plt.figure(figsize=(10,5))

monthly.plot(kind="bar")

plt.title("Average Monthly Sales")

plt.show()

#Average monthly sales exhibit mild seasonal variation.
# February has the highest average sales, while January has the lowest.
# However, differences across months are relatively small,
# indicating that seasonality has a moderate influence on sales compared with other factors such as promotions and events.


#____________________________
#Sales by Week of Month
weekday = sample.groupby("wday")["sales"].mean()

plt.figure(figsize=(10,5))

weekday.plot(kind="bar")

plt.title("Sales by Weekday")

plt.show()

#Sales exhibit a clear weekly pattern,
# with higher average sales on certain days of the week and lower sales on others.
# This weekly seasonality is more pronounced than the monthly seasonality,
# indicating that the day of the week is an important feature for forecasting sales.

#important to forecasting sales


#____________________________
#Weekend effect on sales
plt.figure(figsize=(8,5))

sns.boxplot(data=sample,
            x="is_weekend",
            y="sales")

plt.show()

#The weekend boxplot confirms the weekly pattern observed previously.
# Weekend days generally have a higher typical sales range and more frequent moderately high sales compared to weekdays.
# Although the highest individual sales value occurs on a weekday,
# it is likely associated with a special event or promotion rather than the regular weekly pattern.

#____________________________
#SNAP effect on sales
print(df.groupby("snap")["sales"].mean())

print(df.groupby("snap")["sales"].median())
########Result##########
#snap
#0    1.362728
#1    1.537341
plt.figure(figsize=(8,5))

sns.boxplot(data=sample,
            x="snap",
            y="sales")

plt.show()

#SNAP Effect:
#The boxplot shows little visible difference between SNAP and non-SNAP days because sales are heavily right-skewed and the median is zero for both groups.
# However, the average sales increase from 1.36 on non-SNAP days to 1.54 on SNAP days (approximately 13% higher),
# indicating that SNAP has a positive, though moderate, effect on sales.


#____________________________
#Event effect
print(df["is_event"].value_counts())

#is_event
#0    41673756
#1     3635941

print(df.groupby("is_event")["sales"].mean())
#is_event
#0    1.426193
#1    1.353696

print(df.groupby("is_event")["sales"].median())
#is_event
#0    0.0
#1    0.0
plt.figure(figsize=(8,5))

sns.boxplot(data=sample,
            x="is_event",
            y="sales")

plt.show()

#Event Effect:
#Event days represent approximately 8% of the observations.
# The average sales on event days (1.354) are slightly lower than on non-event days (1.426),
# while the median sales remain zero for both groups.
# This suggests that the binary is_event feature alone does not show a strong positive relationship with sales.
# Additional event-related features such as event_impact and event_count may provide a better representation of event influence.

print(df[["event_count", "sales"]].corr())

print(df[["event_impact", "sales"]].corr())

#Event Analysis:
#The binary is_event feature does not show a clear positive relationship with sales.
# Event days account for approximately 8% of the dataset and have a slightly lower average sales value than non-event days.
# Furthermore, event_count has virtually no correlation with sales (r = -0.004).
# In contrast, event_impact shows a weak positive correlation (r = 0.158),
# suggesting that the intensity of an event is more informative than simply indicating whether an event occurred.

#____________________________
#Prices vs Sales
plt.figure(figsize=(10,5))

sns.scatterplot(data=sample,
                x="sell_price",
                y="sales")

plt.show()
print(df[["sell_price", "sales"]].corr())

#Price vs. Sales Analysis:
#The scatter plot indicates a negative relationship between product price and sales volume.
# High sales volumes occur almost exclusively among low-priced products,
# while higher-priced products consistently exhibit lower sales volumes.
# The Pearson correlation coefficient between sell_price and sales is -0.150,
# indicating a weak negative linear relationship.
# This suggests that although higher prices generally correspond to lower sales,
# the relationship is likely non-linear and influenced by additional factors such as promotions, product categories, and demand patterns.


#____________________________
#Correlation Heatmap
plt.figure(figsize=(15,10))

sns.heatmap(sample.corr(numeric_only=True),
            annot=True,
            cmap="coolwarm")

plt.show()

#Highly correlated engineered features were identified.
# Since the final forecasting model is expected to be based on deep learning (LSTM/RNN),
# these features were retained. However, for linear models, redundant features should be removed to reduce multicollinearity.


print(df["price_flag"].value_counts())
# Remove constant feature
df.drop(columns=["price_flag"], inplace=True)

print(df.shape)

#Constant Feature Removal:
#The price_flag feature contained only a single value (0) across all observations,
# providing no predictive information. Therefore, it was removed from the dataset before modeling.

print(df.info())

df.to_csv(os.path.join(DATA_DIR, "clean_dataset.csv"), index=False)

print("Clean dataset saved successfully!")
