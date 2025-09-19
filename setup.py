#!/usr/bin/env python3
"""
Setup script for Face Recognition API
This script downloads necessary files and sets up the environment
"""

import os
import urllib.request
import sys

def download_dlib_predictor():
    """Download the dlib shape predictor file"""
    predictor_url = "https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat"
    predictor_file = "shape_predictor_68_face_landmarks.dat"
    
    if os.path.exists(predictor_file):
        print(f"✅ {predictor_file} already exists")
        return True
    
    print(f"📥 Downloading {predictor_file}...")
    print("This may take a few minutes (file is ~68MB)...")
    
    try:
        urllib.request.urlretrieve(predictor_url, predictor_file)
        print(f"✅ Successfully downloaded {predictor_file}")
        return True
    except Exception as e:
        print(f"❌ Failed to download {predictor_file}: {e}")
        print(f"Please manually download from: {predictor_url}")
        return False

def create_directories():
    """Create necessary directories"""
    directories = [
        "known_faces",
        "temp_uploads",
        "logs"
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"📁 Created directory: {directory}")
        else:
            print(f"✅ Directory exists: {directory}")

def create_sample_env():
    """Create a sample .env file"""
    env_content = """# Face Recognition API Configuration
API_HOST=0.0.0.0
API_PORT=8000
DEBUG=True

# Face Recognition Settings
FACE_RECOGNITION_TOLERANCE=0.6
BLINK_THRESHOLD=0.22
KNOWN_FACES_DIR=known_faces

# Security (change in production)
API_SECRET_KEY=your-secret-key-here
"""
    
    if not os.path.exists(".env"):
        with open(".env", "w") as f:
            f.write(env_content)
        print("✅ Created sample .env file")
    else:
        print("✅ .env file already exists")

def main():
    print("🚀 Setting up Face Recognition API...")
    print("="*50)
    
    # Create directories
    create_directories()
    
    # Download dlib predictor
    if not download_dlib_predictor():
        print("\n⚠️  Warning: dlib predictor not downloaded. Blink detection will be disabled.")
    
    # Create sample environment file
    create_sample_env()
    
    print("\n✅ Setup completed!")
    print("\nNext steps:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Add known faces to the 'known_faces' directory")
    print("3. Run the API: python main.py")
    print("4. Access the API docs at: http://localhost:8000/docs")

if __name__ == "__main__":
    main()