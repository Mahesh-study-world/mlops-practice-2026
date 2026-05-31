from azureml.core import Workspace, Dataset, Datastore
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime, date, timedelta
import sklearn
import joblib
import math
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import mean_squared_error, f1_score, recall_score, precision_score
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
parser.add_argument("--train", type=str, default="tmp/preprocessed.csv",
                    help="Local CSV filename or path inside the datastore")
args = parser.parse_args()
#------------------------------Modeling-------------------------------#
#------------------------------Read_data-------------------------------#
print("Looking for training data file:", args.train)
if os.path.isfile(args.train):
    print(f"Loading local file from: {args.train}")
    df = pd.read_csv(args.train)
else:
    print(f"Local file not found. Loading from datastore path: {args.train}")
    try:
        df = Dataset.Tabular.from_delimited_files(
            path=[(datastore, args.train)],
            validate=False
        ).to_pandas_dataframe()
        print(f"Successfully loaded from datastore: {args.train}")
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load {args.train} from datastore. "
            "Ensure preprocessing.py has run successfully and uploaded tmp/preprocessed.csv to the datastore."
        ) from exc

target_col = "Outcome"
test_size = .2
y = df[target_col]
X = df.drop(target_col, axis=1)

#train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = test_size, random_state=0)

#define estimators
n_estimators = [100, 200, 500]
#------------------------------Run-------------------------------#
run = Run.get_context()
os.makedirs("outputs", exist_ok=True)
for i in n_estimators:
    model_rf = RandomForestClassifier(n_estimators=i).fit(X_train, y_train)
    pred_rf = model_rf.predict(X_test)
    rmse = math.sqrt(mean_squared_error(y_true = y_test, y_pred = pred_rf))
    run.log("rmse", rmse)
    run.log("train_size", X_train.size)
    run.log("split_size", test_size)
    run.log("estimators", i)
    run.log("precision", precision_score(y_test, pred_rf))
    run.log("f1-score", f1_score(y_test, pred_rf))
    run.log("recall", recall_score(y_test, pred_rf))

    model_name = "model_estimator_" + str(i) + ".pkl"
    filename = "outputs/" + model_name
    joblib.dump(value = model_rf, filename = filename)
    run.upload_file(name=model_name, path_or_stream = filename)

run.complete()
#------------------------------Export Data-------------------------------#
path = "tmp/"
try:
    os.mkdir(path)
except OSError:
    print("Creation of directory %s failed!" % path)
else:
    print("Sucessfully created the directory %s" % path)

temp_path = path + "training.csv"
X_train.to_csv(temp_path)

filename1 = "tmp/" + model_name
joblib.dump(value=model_rf, filename = filename1)
#------------------------------To Datastore-------------------------------#
datastr = Datastore.get(ws, data_store_name)
datastr.upload(src_dir = path, target_path = "", overwrite=True)
    
print("Model training completed!")




























