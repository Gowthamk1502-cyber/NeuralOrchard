import os
import subprocess
import sys

# Define Kaggle Dataset Path. 
# Feel free to change this to the exact Kaggle dataset you want!
# E.g., \"sriramr/fruits-fresh-and-rotten-for-classification\"
KAGGLE_DATASET = \"sriramr/fruits-fresh-and-rotten-for-classification\"
DESTINATION_FOLDER = \"dataset\"

def install_kaggle():
    \"\"\"Install the kaggle python package if it is missing.\"\"\"
    try:
        import kaggle
    except ImportError:
        print(\"Kaggle library not found. Installing via pip...\")
        subprocess.check_call([sys.executable, \"-m\", \"pip\", \"install\", \"kaggle\"])

def check_credentials():
    \"\"\"Check if Kaggle API keys exist.\"\"\"
    kaggle_dir = os.path.expanduser(\"~/.kaggle\")
    kaggle_json = os.path.join(kaggle_dir, \"kaggle.json\")
    
    if not os.path.exists(kaggle_json):
        print(\"\\n[ERROR] Kaggle API credentials not found!\")
        print(\"Please go to your Kaggle Account settings, create a New API Token, and place the 'kaggle.json' file in:\")
        print(f\"  {kaggle_dir}\")
        print(\"Then, run this script again.\\n\")
        sys.exit(1)

def download_dataset():
    \"\"\"Download and unzip the dataset using the Kaggle API.\"\"\"
    print(f\"Downloading dataset: {KAGGLE_DATASET} ...\")
    
    if not os.path.exists(DESTINATION_FOLDER):
        os.makedirs(DESTINATION_FOLDER)
        
    try:
        # Importkaggle here so it doesn't fail if just installed.
        import kaggle
        kaggle.api.authenticate()
        
        # Download files and unzip
        kaggle.api.dataset_download_files(KAGGLE_DATASET, path=DESTINATION_FOLDER, unzip=True)
        print(f\"\\n[SUCCESS] Dataset downloaded and extracted to ./{DESTINATION_FOLDER}/\")
    except Exception as e:
        print(f\"\\n[ERROR] Failed to download dataset: {e}\")

if __name__ == \"__main__\":
    print(\"=== Intelligent Fruit Quality Management Dataset Downloader ===\\n\")
    install_kaggle()
    check_credentials()
    download_dataset()
