#!/usr/bin/env python3
"""
Script to download Word2Vec models from the model server
Used by the GitHub Classroom autograder for Assignment 3
"""

import os
import sys
import json
import requests
from pathlib import Path

SERVER_URL = "https://mse-msci-641.uwaterloo.ca"
ADMIN_API_KEY = os.environ.get("MODEL_SERVER_API_KEY")
DOWNLOAD_DIR = "downloaded_models"

if not ADMIN_API_KEY:
    print("Error: MODEL_SERVER_API_KEY not found in environment variables")
    sys.exit(1)

def download_model(model_id, config_name):
    """
    Download a model from the server
    
    Args:
        model_id: ID of the model to download
        config_name: Configuration name to save the model as
    
    Returns:
        Path to the downloaded model
    """
    Path(DOWNLOAD_DIR).mkdir(exist_ok=True)
    
    url = f"{SERVER_URL}/download/{model_id}"
    headers = {"X-API-Key": ADMIN_API_KEY}
    
    response = requests.get(url, headers=headers, stream=True)
    
    if response.status_code == 200:
        # Determine file extension based on content type or model_id
        if model_id.endswith('.model') or 'word2vec' in config_name.lower():
            output_path = os.path.join(DOWNLOAD_DIR, f"{config_name}.model")
        else:
            output_path = os.path.join(DOWNLOAD_DIR, f"{config_name}.pkl")
        
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded model: {model_id} as {config_name}")
        return output_path
    else:
        print(f"Error downloading model {model_id}: {response.text}")
        return None

def main():
    # Check if model_ids.json exists
    if not os.path.exists("model_ids.json"):
        print("model_ids.json not found. Student hasn't uploaded models yet.")
        sys.exit(1)
    
    # Load model IDs
    with open("model_ids.json", "r") as f:
        try:
            model_ids = json.load(f)
        except json.JSONDecodeError:
            print("Error: model_ids.json is not valid JSON")
            sys.exit(1)
    
    # Download each model
    Path(DOWNLOAD_DIR).mkdir(exist_ok=True)
    
    # Expected configurations for Assignment 3
    expected_configs = [
        "word2vec_amazon_reviews",
        "word2vec_model",
        "word2vec"  # Allow some flexibility in naming
    ]
    
    success = True
    models_downloaded = 0
    
    # Try to download models with expected configuration names
    for config in expected_configs:
        if config in model_ids:
            model_id = model_ids[config]
            print(f"Downloading Word2Vec model for {config}...")
            if download_model(model_id, config) is not None:
                models_downloaded += 1
            else:
                success = False
        else:
            print(f"Configuration {config} not found in model_ids.json")
    
    # If no models with expected names, try to download any available models
    if models_downloaded == 0:
        print("No models with expected configuration names found.")
        print("Attempting to download any available models...")
        
        for config, model_id in model_ids.items():
            print(f"Downloading model for {config}...")
            if download_model(model_id, config) is not None:
                models_downloaded += 1
                success = True
            else:
                success = False
            break  # Download at least one model for testing
    
    if models_downloaded > 0:
        print(f"Successfully downloaded {models_downloaded} model(s)")
    else:
        print("No models could be downloaded. Check the model_ids.json file and server connectivity.")
        sys.exit(1)
    
    if not success:
        print("Some models could not be downloaded. Check the warnings above.")
        sys.exit(1)

if __name__ == "__main__":
    main()