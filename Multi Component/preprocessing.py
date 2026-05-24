from azureml.core import Workspace, Dataset, Datastore
import pandas as pd
from sklearn.preprocessing import QuantileTransformer
from azureml.core.authentication import InteractiveLoginAuthentication
import numpy as np
import os
from datetime import datetime, date, timedelta
import argparse
import matplotlib.pyplot as plt #to plot charts
import warnings #avoid warning flash
warnings.filterwarnings('ignore')

#-----------------------------XX-----------------------------------#
############ only place in python script not required in pipeline
interactive_auth = InteractiveLoginAuthentication(
    tenant_id=os.getenv("AZURE_TENANT_ID"), force=True)

ws = Workspace(
    subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
    resource_group=os.getenv("AZURE_RESOURCE_GROUP"),
    workspace_name=os.getenv("AZURE_WORKSPACE_NAME"), 
    auth=interactive_auth) 
print(ws.name, ws.resource_group, ws.location, ws.subscription_id, sep = '\n')
 
#Name of blob datastore
data_store_name = 'workspaceblobstore'
#Name of Azure blob container 
container_name = os.getenv("BLOB_CONTAINER") 
#Name of Storage Account
account_name = os.getenv("BLOB_ACCOUNTNAME")

#Key of Blob Account
#account_key = os.getenv("BLOB_ACCOUNT_KEY")

parser = argparse.ArgumentParser()
parser.add_argument("--prep", type=str)
args = parser.parse_args()

datastore = Datastore.get(ws, 'workspaceblobstore')

from azureml.core import Run
run = Run.get_context()

#-----------------------------XX-----------------------------------#
#Read csv file
df = Dataset.Tabular.from_delimited_files(path=[(datastore, args.prep)]).to_pandas_dataframe()
print("Shape of Dataframe", df.shape)
#-----------------------------XX-----------------------------------#

#dropping duplicate values - checking if there are any duplicate rows and dropping if any
df = df.drop_duplicates()

"""
1. Mean (Average)
The mean is the sum of all values divided by the number of values.
Formula
Mean=∑xn\text{Mean} = \frac{\sum x}{n}Mean=n∑x
Where:
∑x\sum x∑x = sum of all values
nnn = total number of values
Example
Data:
2, 4, 6, 8
Step 1: Add all numbers
2 + 4 + 6 + 8 = 20
Step 2: Count numbers
4 numbers
Step 3: Divide
20 / 4 = 5
Mean = 5
2. Median
The median is the middle value after arranging numbers in order.
Case 1 — Odd Number of Values
Data:
1, 3, 5, 7, 9
Middle value:
5
Median = 5
Case 2 — Even Number of Values
Data:
2, 4, 6, 8
Middle numbers:
4 and 6
Average them:
(4 + 6) / 2 = 5
Median = 5
3. Mode
The mode is the value that appears most frequently.
Example
Data:
1, 2, 2, 3, 4, 4, 4, 5
Occurrences:
Number	Count
1	1
2	2
3	1
4	3
5	1
Most repeated value:
4
Mode = 4


"""

#Cleaning data
#replacing 0 values with median of that column
df['Glucose']=df['Glucose'].replace(0,df['Glucose'].mean())#normal distribution
df['BloodPressure']=df['BloodPressure'].replace(0,df['BloodPressure'].mean())#normal distribution
df['SkinThickness']=df['SkinThickness'].replace(0,df['SkinThickness'].median())#skewed distribution
df['Insulin']=df['Insulin'].replace(0,df['Insulin'].median())#skewed distribution
df['BMI']=df['BMI'].replace(0,df['BMI'].median())#
#df_selected = df.drop(['BloodPressure','Insulin','DiabetesPedigreeFunction'],axis='columns')
df_selected = df[['Pregnancies', 'Glucose','SkinThickness','BMI','Age','Outcome']]
#Encoding
x=df_selected

"""
A quartile divides ordered data into 4 equal parts.
Quartiles help understand how data is distributed.
The 3 Main Quartiles
Quartile	Meaning
Q1	First quartile (25%)
Q2	Second quartile (50%) = Median
Q3	Third quartile (75%)
Visual Understanding
0% ---- Q1 ---- Q2 ---- Q3 ---- 100%
       25%      50%      75%
Q1 → 25% of values are below this
Q2 → middle value (median)
Q3 → 75% of values are below this

QuantileTransformer is a preprocessing technique in scikit-learn used to transform features so they follow a specific distribution.
It is commonly used before training ML models to reduce the effect of:
outliers
skewed data
non-normal distributions
What Does QuantileTransformer Do?
It transforms data using quantiles.
It maps original values into:
a uniform distribution
or a normal (Gaussian) distribution

Intuition
Suppose your data is:
[1, 2, 3, 1000]
The value 1000 is an outlier.
Normal scaling methods like MinMaxScaler get distorted.
QuantileTransformer ranks the values instead of using raw magnitude.

1. fit()
Learns parameters from the data.
Example:
mean and standard deviation in StandardScaler
quantiles in QuantileTransformer
min/max values in MinMaxScaler
Example
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaler.fit(X_train)
Now the scaler has learned:
mean
std deviation
from X_train.
2. transform()
Uses learned parameters to transform data.
X_scaled = scaler.transform(X_train)
No learning happens here.
Only transformation.
3. fit_transform()
Combines both steps:
X_scaled = scaler.fit_transform(X_train)
Equivalent to:
scaler.fit(X_train)
X_scaled = scaler.transform(X_train)
Visual Flow
fit()           -> learn parameters
transform()     -> apply transformation
fit_transform() -> both together
 
 
Real Example with StandardScaler
Dataset
X = [[1], [2], [3], [4]]
Using fit()
scaler.fit(X)
Learns:
mean = 2.5
std = 1.118
Using transform()
scaler.transform(X)
Output:
[-1.34, -0.44, 0.44, 1.34]
Using fit_transform()
scaler.fit_transform(X)
Does both in one line.
 

"""


quantile  = QuantileTransformer()
X = quantile.fit_transform(x)
df_new=quantile.transform(X)
df_new=pd.DataFrame(X)
df_new.columns = ['Pregnancies', 'Glucose','SkinThickness','BMI','Age','Outcome']

#-----------------------------XX-----------------------------------#
#Exporting the file
path = "tmp/"
try:
    os.mkdir(path)
except OSError:
    print("Creation of directory %s failed" % path)
else:
    print("Sucessfully created the directory %s " % path)
    
temp_path = path + "preprocessed.csv"
df_new.to_csv(temp_path)

#Now to datastore
datastr = Datastore.get(ws, "workspaceblobstore")
datastr.upload(src_dir = path, target_path="", overwrite=True)
#-----------------------------XX-----------------------------------#
print("Completed Preprocessing Process!")