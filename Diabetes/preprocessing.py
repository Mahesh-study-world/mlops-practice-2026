from azureml.core import Workspace, Dataset, Datastore
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime, date, timedelta
from sklearn.preprocessing import QuantileTransformer
from azureml.core.authentication import InteractiveLoginAuthentication
from azureml.core import Run

#------------------------------Auth-------------------------------#
# Prefer Workspace.from_config() when running inside AML.
# Fall back to env vars if no config file exists.
try:
    ws = Workspace.from_config()
except Exception:
    interactive_auth = InteractiveLoginAuthentication(tenant_id=os.getenv("AZURE_TENANT_ID"), force=True)
    ws = Workspace(
        subscription_id=os.getenv("AZURE_SUBSCRIPTION_ID"),
        workspace_name=os.getenv("AZURE_WORKSPACE_NAME"),
        resource_group=os.getenv("AZURE_RESOURCE_GROUP"),
        auth=interactive_auth)

#------------------------------End Auth-------------------------------#
#------------------------------Data Import-------------------------------#

data_store_name = "workspaceblobstore"
container_name = os.getenv("BLOB_CONTAINER", "ram5308115514")
account_name = os.getenv("BLOB_ACCOUNTNAME", "ram5308115514")

datastore = Datastore.get(ws, data_store_name)

#------------------------------Argparser-------------------------------#
parser = argparse.ArgumentParser()
parser.add_argument("--prep", type=str, default="tmp/wrangled.csv",
                    help="Local CSV filename or path inside the datastore")
args = parser.parse_args()
#------------------------------Run-------------------------------#
run = Run.get_context()
#------------------------------Read_data-------------------------------#
print("Looking for preprocessed input file:", args.prep)
if os.path.isfile(args.prep):
    print(f"Loading local file from: {args.prep}")
    df = pd.read_csv(args.prep)
else:
    print(f"Local file not found. Loading from datastore path: {args.prep}")
    try:
        df = Dataset.Tabular.from_delimited_files(
            path=[(datastore, args.prep)],
            validate=False
        ).to_pandas_dataframe()
        print(f"Successfully loaded from datastore: {args.prep}")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load {args.prep} from datastore. "
            "Ensure data_wrangling.py has run successfully and uploaded tmp/wrangled.csv to the datastore."
        ) from exc

#------------------------------Transf/prep-------------------------------#
#Drop duplicates
df = df.drop_duplicates()

#Pregnancies	Glucose	BloodPressure	SkinThickness	Insulin	BMI	DiabetesPedigreeFunction	Age	Outcome
df['Glucose'] = df['Glucose'].replace(0, df['Glucose'].mean())
df['BloodPressure'] = df['BloodPressure'].replace(0, df['BloodPressure'].mean())
df['SkinThickness'] = df['SkinThickness'].replace(0, df['SkinThickness'].median())
df['Insulin'] = df['Insulin'].replace(0, df['Insulin'].median())
df['BMI'] = df['BMI'].replace(0, df['BMI'].median())

#Transform them
df_selected = df[['Pregnancies','Glucose','SkinThickness','BMI','Age','Outcome']]
x = df_selected
quantile = QuantileTransformer()
X = quantile.fit_transform(x)
df_new = quantile.transform(X)
df_new = pd.DataFrame(X)
df_new.columns = ['Pregnancies','Glucose','SkinThickness','BMI','Age','Outcome']

#------------------------------Export Data-------------------------------#
path = "tmp/"
try:
    os.mkdir(path)
except OSError:
    print("Creation of directory %s failed!" % path)
else:
    print("Sucessfully created the directory %s" % path)

temp_path = path + "preprocessed.csv"
df_new.to_csv(temp_path)

#------------------------------To Datastore-------------------------------#
datastr = Datastore.get(ws, data_store_name)
datastr.upload(src_dir = path, target_path = "", overwrite=True)


print("Data preprocessing Completed!")








