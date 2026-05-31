################################################################################
# Diabetes project — run instructions (top-of-file helper)
#
# Quick run-order (recommended):
# 1) data_wrangling.py    - ingest/load raw data and upload to workspace datastore
# 2) preprocessing.py     - clean and transform data; write processed dataset
# 3) modeling.py          - train model and save model file (e.g. model_ridge.pkl)
# 4) score2.py / score.py - run local inference tests against saved model
# 5) pipeline.ipynb       - optional: execute notebook or pipeline to reproduce
#
# Pre-flight (set environment variables in PowerShell or your compute):
# Example PowerShell (do NOT commit secrets into code):
# $env:AZURE_TENANT_ID = "<your-tenant-id>"
# $env:AZURE_SUBSCRIPTION_ID = "<your-sub-id>"
# $env:AZURE_RESOURCE_GROUP = "<your-rg>"
# $env:AZURE_WORKSPACE_NAME = "<your-ws>"
# $env:BLOB_CONTAINER = "<your-container>"
# $env:BLOB_ACCOUNTNAME = "<your-storage-account>"
# # If you must run locally and need the storage key (avoid committing):
# $env:BLOB_ACCOUNT_KEY = "<your-storage-key>"
#
# How to run (from project folder `...\Mlops-main\Diabetes`):
# python data_wrangling.py --input-data "diabetes.csv"    # or path in datastore
# python preprocessing.py --prep "arg_if_required"
# python modeling.py
# python score2.py    # or `python score.py` to test inference locally
#
# Notes:
# - Run scripts in the above order because later steps depend on outputs (processed
#   data, saved model) produced earlier steps.
# - If a script uses `InteractiveLoginAuthentication`, authenticate interactively
#   on the compute or run `az login` in your shell first.
# - Use environment variables (shown above) instead of hardcoding credentials.
# - When you create cloud endpoints (ACI/AKS) for testing, delete them after use
#   to avoid charges: call `service.delete()` in your notebook or script.
# - If any step fails, run it in an interactive notebook cell to inspect errors
#   and printed paths. I can help debug specific failures if you paste the trace.
################################################################################

from azureml.core import Workspace, Dataset, Datastore
import pandas as pd
import numpy as np
import os
import argparse
from datetime import datetime, date, timedelta
from azureml.core.authentication import InteractiveLoginAuthentication
from azureml.core import Run

#------------------------------Auth-------------------------------#
# Prefer Workspace.from_config() when running inside the AML workspace.
# Fall back to the notebook workspace values if no config file exists.
try:
    ws = Workspace.from_config()
except Exception:
    tenant_id = os.getenv("AZURE_TENANT_ID")
    subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
    workspace_name = os.getenv("AZURE_WORKSPACE_NAME")
    resource_group = os.getenv("AZURE_RESOURCE_GROUP")
    if not all([tenant_id, subscription_id, workspace_name, resource_group]):
        raise ValueError(
            "Workspace configuration not found and required Azure env vars are missing. "
            "Set AZURE_TENANT_ID, AZURE_SUBSCRIPTION_ID, AZURE_WORKSPACE_NAME, AZURE_RESOURCE_GROUP."
        )
    interactive_auth = InteractiveLoginAuthentication(tenant_id=tenant_id, force=True)
    ws = Workspace(
        subscription_id=subscription_id,
        workspace_name=workspace_name,
        resource_group=resource_group,
        auth=interactive_auth)

#------------------------------End Auth-------------------------------#
#------------------------------Data Import-------------------------------#

data_store_name = "workspaceblobstore"
container_name = os.getenv("BLOB_CONTAINER")
account_name = os.getenv("BLOB_ACCOUNTNAME")
dataset_asset_name = os.getenv("AML_DATASET_NAME", "mlops-dataset")

datastore = Datastore.get(ws, data_store_name)

#------------------------------Argparser-------------------------------#
parser = argparse.ArgumentParser()
parser.add_argument("--input-data", type=str, default="diabetes.csv",
                    help="Local CSV filename or path inside the datastore")
args = parser.parse_args()
#------------------------------Run-------------------------------#
run = Run.get_context()
#------------------------------Read_data-------------------------------#
print("Current working directory:", os.getcwd())
print("Looking for local input file:", args.input_data)
possible_local_paths = [
    args.input_data,
    os.path.join("..", "Multi Component", args.input_data),
    os.path.join("..", args.input_data),
]
print("Possible local search paths:", possible_local_paths)
local_input_path = next((p for p in possible_local_paths if os.path.isfile(p)), None)
if local_input_path:
    print(f"Loading local file from: {local_input_path}")
    df = pd.read_csv(local_input_path)
else:
    print("Local CSV file not found in the current repo paths.")
    print(f"Checking registered dataset asset: {dataset_asset_name}")
    try:
        dataset_asset = Dataset.get_by_name(ws, name=dataset_asset_name)
        print(f"Loading registered dataset asset: {dataset_asset_name}")
        df = dataset_asset.to_pandas_dataframe()
    except Exception as ds_exc:
        print(f"Registered dataset asset '{dataset_asset_name}' not available or failed to load: {ds_exc}")
        print(f"Attempting to load from datastore path: {args.input_data}")
        if not args.input_data:
            raise ValueError("The --input-data argument is required if local file is not available.")
        try:
            df = Dataset.Tabular.from_delimited_files(
                path=[(datastore, args.input_data)],
                validate=False,
            ).to_pandas_dataframe()
        except Exception as exc:
            raise RuntimeError(
                "Failed to load the dataset from the workspace datastore. "
                "Ensure the CSV file exists in the datastore path or upload it first. "
                f"You can also run this script with --input-data <local-path> if the file is local."
            ) from exc

print("Shape of df", df.shape)

#------------------------------Export Data-------------------------------#
path = "tmp/"
try:
    os.mkdir(path)
except OSError:
    print("Creation of directory %s failed!" % path)
else:
    print("Sucessfully created the directory %s" % path)

temp_path = path + "wrangled.csv"
df.to_csv(temp_path)

#------------------------------To Datastore-------------------------------#
datastr = Datastore.get(ws, data_store_name)
datastr.upload(src_dir = path, target_path = "", overwrite=True)

print("Data Wrangling Completed!")






















