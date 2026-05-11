#!/usr/bin/env python3
"""
Test script for MSE 641 Assignment 3 - Word2Vec Training.
This script tests if the assignment output files and models are correct.
"""

import os
import sys
import argparse
import json
import numpy as np
from pathlib import Path

# Configuration
MODELS_DIR = "downloaded_models"
REQUIRED_FILES = [
    "main.py",
    "word_similarities.json",
    "analysis.txt",
    "model_ids.json"
]

def check_models_downloaded():
    """Check if the Word2Vec model has been downloaded."""
    if not os.path.exists(MODELS_DIR):
        print(f"❌ Models directory not found: {MODELS_DIR}")
        return False
    
    # Look for Word2Vec model file
    model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith(('.model', '.pkl'))]
    
    if not model_files:
        print(f"❌ No Word2Vec model found in {MODELS_DIR}")
        return False
    
    model_file = os.path.join(MODELS_DIR, model_files[0])
    
    # Try to load the model to verify it's valid
    try:
        # Try different loading methods for Gensim models
        try:
            from gensim.models import Word2Vec
            model = Word2Vec.load(model_file)
            print(f"✅ Valid Gensim Word2Vec model: {model_files[0]}")
        except:
            # Try loading as pickle for alternative formats
            import pickle
            with open(model_file, 'rb') as f:
                model = pickle.load(f)
            
            # Check if it has Word2Vec-like attributes
            if hasattr(model, 'wv') or hasattr(model, 'most_similar'):
                print(f"✅ Valid Word2Vec-compatible model: {model_files[0]}")
            else:
                print(f"❌ Model doesn't appear to be Word2Vec compatible: {model_files[0]}")
                return False
        
        print("\nModels check: ✅ PASS")
        return True
    
    except Exception as e:
        print(f"❌ Error loading model {model_files[0]}: {e}")
        print("\nModels check: ❌ FAIL")
        return False

def check_code_structure():
    """Check if required files exist and have necessary structure."""
    all_files_exist = True
    for file in REQUIRED_FILES:
        if not os.path.exists(file):
            print(f"❌ Required file not found: {file}")
            all_files_exist = False
        else:
            print(f"✅ File found: {file}")
    
    if not all_files_exist:
        print("\nCode structure check: ❌ FAIL")
        return False
    
    # Check if main.py contains necessary imports and functions
    with open("main.py", "r") as f:
        content = f.read()
    
    required_patterns = [
        "from gensim.models import Word2Vec",  # Should import Word2Vec
        "def train_word2vec_model",           # Should have training function
        "def find_similar_words",             # Should have similarity function
        "def analyze_word_similarities",      # Should have analysis function
    ]
    
    all_patterns_found = True
    for pattern in required_patterns:
        if pattern not in content:
            print(f"❌ Required pattern not found in main.py: {pattern}")
            all_patterns_found = False
        else:
            print(f"✅ Pattern found in main.py: {pattern}")
    
    # Check model_ids.json structure
    try:
        with open("model_ids.json", "r") as f:
            model_ids = json.load(f)
        
        if not isinstance(model_ids, dict):
            print("❌ model_ids.json should contain a dictionary")
            all_patterns_found = False
        else:
            print("✅ model_ids.json is properly formatted")
    
    except Exception as e:
        print(f"❌ Error reading model_ids.json: {e}")
        all_patterns_found = False
    
    status = "✅ PASS" if all_patterns_found else "❌ FAIL"
    print(f"\nCode structure check: {status}")
    return all_patterns_found

def check_similarities_format():
    """Check if word_similarities.json has the correct format."""
    if not os.path.exists("word_similarities.json"):
        print("❌ word_similarities.json not found")
        print("\nSimilarities format check: ❌ FAIL")
        return False
    
    try:
        with open("word_similarities.json", "r") as f:
            similarities = json.load(f)
        
        # Check required keys
        required_keys = ["good_similar", "bad_similar", "analysis"]
        has_required_keys = True
        for key in required_keys:
            if key not in similarities:
                print(f"❌ Missing key in word_similarities.json: {key}")
                has_required_keys = False
        
        if not has_required_keys:
            print("\nSimilarities format check: ❌ FAIL")
            return False
        
        # Check good_similar format
        good_similar = similarities["good_similar"]
        if not isinstance(good_similar, list) or len(good_similar) == 0:
            print("❌ good_similar should be a non-empty list")
            print("\nSimilarities format check: ❌ FAIL")
            return False
        
        # Check if entries are in the correct format [word, score]
        for i, entry in enumerate(good_similar[:5]):  # Check first 5 entries
            if not isinstance(entry, list) or len(entry) != 2:
                print(f"❌ good_similar entry {i} should be [word, score] format")
                print("\nSimilarities format check: ❌ FAIL")
                return False
            
            word, score = entry
            if not isinstance(word, str) or not isinstance(score, (int, float)):
                print(f"❌ good_similar entry {i} has incorrect types")
                print("\nSimilarities format check: ❌ FAIL")
                return False
        
        # Check bad_similar format
        bad_similar = similarities["bad_similar"]
        if not isinstance(bad_similar, list) or len(bad_similar) == 0:
            print("❌ bad_similar should be a non-empty list")
            print("\nSimilarities format check: ❌ FAIL")
            return False
        
        # Check if we have close to 20 similar words for each
        if len(good_similar) < 10:
            print(f"⚠️ Warning: Only {len(good_similar)} similar words found for 'good' (expected ~20)")
        
        if len(bad_similar) < 10:
            print(f"⚠️ Warning: Only {len(bad_similar)} similar words found for 'bad' (expected ~20)")
        
        # Check analysis section
        analysis = similarities["analysis"]
        if not isinstance(analysis, dict):
            print("❌ analysis section should be a dictionary")
            print("\nSimilarities format check: ❌ FAIL")
            return False
        
        print("✅ word_similarities.json has correct format")
        print(f"✅ Found {len(good_similar)} similar words for 'good'")
        print(f"✅ Found {len(bad_similar)} similar words for 'bad'")
        print("✅ Analysis section is properly structured")
        
        print("\nSimilarities format check: ✅ PASS")
        return True
    
    except Exception as e:
        print(f"❌ Error checking word_similarities.json: {e}")
        print("\nSimilarities format check: ❌ FAIL")
        return False

def check_analysis_file():
    """Check if analysis.txt exists and has reasonable content."""
    if not os.path.exists("analysis.txt"):
        print("❌ analysis.txt not found")
        print("\nAnalysis file check: ❌ FAIL")
        return False
    
    try:
        with open("analysis.txt", "r", encoding='utf-8') as f:
            content = f.read().strip()
        
        if len(content) < 100:
            print("⚠️ Warning: analysis.txt seems quite short (less than 100 characters)")
        
        # Check for some expected content patterns
        content_lower = content.lower()
        expected_words = ["good", "bad", "similar", "word2vec"]
        missing_words = [word for word in expected_words if word not in content_lower]
        
        if missing_words:
            print(f"⚠️ Warning: Expected words not found in analysis: {missing_words}")
        
        # Check if it's not just a placeholder
        placeholder_indicators = ["todo", "your analysis here", "replace this"]
        if any(indicator in content_lower for indicator in placeholder_indicators):
            print("❌ analysis.txt appears to contain placeholder text")
            print("\nAnalysis file check: ❌ FAIL")
            return False
        
        print("✅ analysis.txt found and appears to have content")
        print(f"✅ Analysis length: {len(content)} characters")
        
        print("\nAnalysis file check: ✅ PASS")
        return True
    
    except Exception as e:
        print(f"❌ Error reading analysis.txt: {e}")
        print("\nAnalysis file check: ❌ FAIL")
        return False

def test_model_functionality():
    """Test if the downloaded model can perform similarity queries."""
    if not os.path.exists(MODELS_DIR):
        print("❌ Models directory not found for functionality test")
        print("\nModel functionality check: ❌ FAIL")
        return False
    
    model_files = [f for f in os.listdir(MODELS_DIR) if f.endswith(('.model', '.pkl'))]
    
    if not model_files:
        print("❌ No model files found for functionality test")
        print("\nModel functionality check: ❌ FAIL")
        return False
    
    model_file = os.path.join(MODELS_DIR, model_files[0])
    
    try:
        # Try to load and test the model
        try:
            from gensim.models import Word2Vec
            model = Word2Vec.load(model_file)
            
            # Test if 'good' and 'bad' are in vocabulary
            if 'good' not in model.wv.key_to_index:
                print("⚠️ Warning: 'good' not found in model vocabulary")
            else:
                # Try to get similar words
                similar_good = model.wv.most_similar('good', topn=5)
                print(f"✅ Successfully found similar words to 'good': {[w for w, s in similar_good]}")
            
            if 'bad' not in model.wv.key_to_index:
                print("⚠️ Warning: 'bad' not found in model vocabulary")
            else:
                # Try to get similar words
                similar_bad = model.wv.most_similar('bad', topn=5)
                print(f"✅ Successfully found similar words to 'bad': {[w for w, s in similar_bad]}")
            
            print("✅ Model can perform similarity queries")
            print("\nModel functionality check: ✅ PASS")
            return True
        
        except Exception as e:
            print(f"❌ Error testing Gensim model functionality: {e}")
            print("\nModel functionality check: ❌ FAIL")
            return False
    
    except Exception as e:
        print(f"❌ Error in model functionality test: {e}")
        print("\nModel functionality check: ❌ FAIL")
        return False

def check_imports():
    """Check if required libraries are imported correctly."""
    with open("main.py", "r") as f:
        content = f.read()
    
    required_imports = [
        "from gensim.models import Word2Vec",
        "import json",
        "import numpy",
    ]
    
    all_imports_found = True
    for import_statement in required_imports:
        if import_statement not in content:
            # Check for alternative import patterns
            if "gensim" in import_statement and "gensim" in content:
                print(f"✅ Gensim import found (alternative pattern)")
            elif "json" in import_statement and "import json" in content:
                print(f"✅ JSON import found")
            elif "numpy" in import_statement and ("import numpy" in content or "import numpy as np" in content):
                print(f"✅ NumPy import found")
            else:
                print(f"❌ Required import not found: {import_statement}")
                all_imports_found = False
        else:
            print(f"✅ Import found: {import_statement}")
    
    status = "✅ PASS" if all_imports_found else "❌ FAIL"
    print(f"\nImports check: {status}")
    return all_imports_found

def run_all_tests():
    """Run all tests."""
    print("\n========== Testing Assignment 3 - Word2Vec ==========\n")
    
    # Run the tests
    models_ok = check_models_downloaded()
    structure_ok = check_code_structure()
    similarities_ok = check_similarities_format()
    analysis_ok = check_analysis_file()
    functionality_ok = test_model_functionality()
    imports_ok = check_imports()
    
    # Print summary
    print("\n========== Test Summary ==========")
    print(f"1. Models downloaded and valid: {'✅ PASS' if models_ok else '❌ FAIL'}")
    print(f"2. Code structure: {'✅ PASS' if structure_ok else '❌ FAIL'}")
    print(f"3. Similarities format: {'✅ PASS' if similarities_ok else '❌ FAIL'}")
    print(f"4. Analysis file: {'✅ PASS' if analysis_ok else '❌ FAIL'}")
    print(f"5. Model functionality: {'✅ PASS' if functionality_ok else '❌ FAIL'}")
    print(f"6. Required imports: {'✅ PASS' if imports_ok else '❌ FAIL'}")
    
    all_passed = models_ok and structure_ok and similarities_ok and analysis_ok and functionality_ok and imports_ok
    
    print("\n========== Final Result ==========")
    if all_passed:
        print("✅ All tests PASSED!")
    else:
        print("❌ Some tests FAILED. Please fix the issues before submitting.")
    
    return 0 if all_passed else 1

def main():
    parser = argparse.ArgumentParser(description='Test script for MSE 641 Assignment 3')
    parser.add_argument('--check-models', action='store_true', help='Check if models were downloaded correctly')
    parser.add_argument('--check-structure', action='store_true', help='Check code structure')
    parser.add_argument('--check-similarities', action='store_true', help='Check similarities format')
    parser.add_argument('--check-analysis', action='store_true', help='Check analysis file')
    parser.add_argument('--test-functionality', action='store_true', help='Test model functionality')
    parser.add_argument('--check-imports', action='store_true', help='Check required imports')
    parser.add_argument('--all', action='store_true', help='Run all tests')
    args = parser.parse_args()
    
    # If no specific tests are requested, run all tests
    if not (args.check_models or args.check_structure or args.check_similarities or 
            args.check_analysis or args.test_functionality or args.check_imports) or args.all:
        return run_all_tests()
    
    # Run only requested tests
    results = []
    
    if args.check_models:
        results.append(check_models_downloaded())
    
    if args.check_structure:
        results.append(check_code_structure())
    
    if args.check_similarities:
        results.append(check_similarities_format())
    
    if args.check_analysis:
        results.append(check_analysis_file())
    
    if args.test_functionality:
        results.append(test_model_functionality())
    
    if args.check_imports:
        results.append(check_imports())
    
    # Return success if all requested tests pass
    return 0 if all(results) else 1

if __name__ == "__main__":
    sys.exit(main())