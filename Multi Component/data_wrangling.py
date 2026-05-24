from azureml.core import Workspace, Dataset, Datastore
import pandas as pd
import numpy as np
import os
from azureml.core.authentication import InteractiveLoginAuthentication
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
parser.add_argument("--input-data", type=str)
args = parser.parse_args()

datastore = Datastore.get(ws, 'workspaceblobstore')

from azureml.core import Run
run = Run.get_context()

#-----------------------------XX-----------------------------------#
#Read csv file
#df = Dataset.Tabular.from_delimited_files(path=[(datastore, "train.csv")]).to_pandas_dataframe()
df = Dataset.Tabular.from_delimited_files(path=[(datastore, args.input_data)]).to_pandas_dataframe()
print("Shape of Dataframe", df.shape)

#-----------------------------XX-----------------------------------#
#Exporting the file
path = "tmp/"
try:
    os.mkdir(path)
except OSError:
    print("Creation of directory %s failed" % path)
else:
    print("Sucessfully created the directory %s " % path)
    
temp_path = path + "wranggled.csv"
df.to_csv(temp_path)

#Now to datastore
# Get the default Azure ML datastore named "workspaceblobstore"
# from the current workspace object (ws)
datastr = Datastore.get(ws, "workspaceblobstore")
# Upload all files/folders from the local directory specified by `path`
# to the root location of the datastore
#
# Parameters:
# - src_dir: Local source directory to upload
# - target_path: Destination path inside datastore ("" means root folder)
# - overwrite: Replace existing files if they already exist
datastr.upload(
src_dir=path,
target_path="",
overwrite=True
)
#-----------------------------XX-----------------------------------#
print("Completed Wrangling Process!")