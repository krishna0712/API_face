from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import cv2
import face_recognition
import dlib
import numpy as np
import os
import time
import base64
import io
from PIL import Image
from collections import defaultdict
from typing import List, Dict, Optional
import json
import asyncio
from threading import Thread, Lock
import uvicorn

# Global variables
KNOWN_FACES_DIR = "known_faces"
known_face_encodings = []
known_face_names = []
blink_counters = defaultdict(int)
blinked_users = set()
user_ear_history = defaultdict(list)
verification_timestamps = {}
VERIFICATION_DISPLAY_TIME = 3.0
EYE_AR_THRESH = 0.22
EYE_AR_CONSEC_FRAMES = 1

# Thread safety
lock = Lock()

# Initialize dlib predictor
predictor = None
detector = None

def initialize_dlib():
    """Initialize dlib face landmarks predictor"""
    global predictor, detector
    try:
        predictor_path = "shape_predictor_68_face_landmarks.dat"
        if not os.path.exists(predictor_path):
            print(f"[WARNING] {predictor_path} not found. Blink detection will be disabled.")
            print("Download from: https://github.com/italojs/facial-landmarks-recognition/raw/master/shape_predictor_68_face_landmarks.dat")
            return False
        
        predictor = dlib.shape_predictor(predictor_path)
        detector = dlib.get_frontal_face_detector()
        print("[INFO] dlib landmarks predictor loaded successfully")
        return True
    except Exception as e:
        print(f"[ERROR] Could not load dlib predictor: {e}")
        return False

def load_known_faces():
    """Load known faces from the known_faces directory"""
    global known_face_encodings, known_face_names
    
    if not os.path.exists(KNOWN_FACES_DIR):
        os.makedirs(KNOWN_FACES_DIR)
        return 0
    
    known_face_encodings.clear()
    known_face_names.clear()
    face_count = 0
    
    print(f"[INFO] Loading known faces from {KNOWN_FACES_DIR}...")
    
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            path = os.path.join(KNOWN_FACES_DIR, filename)
            print(f"[INFO] Processing {filename}...")
            try:
                image = face_recognition.load_image_file(path)
                face_locations = face_recognition.face_locations(image, model="hog")
                
                if len(face_locations) == 0:
                    print(f"[WARNING] No face found in {filename}, skipped.")
                    continue
                elif len(face_locations) > 1:
                    print(f"[WARNING] Multiple faces found in {filename}, using the first one.")
                
                encodings = face_recognition.face_encodings(image, face_locations)
                if encodings:
                    known_face_encodings.append(encodings[0])
                    name = os.path.splitext(filename)[0]
                    known_face_names.append(name)
                    face_count += 1
                    print(f"[SUCCESS] Loaded {filename} as '{name}'")
                else:
                    print(f"[WARNING] Could not encode face in {filename}")
            except Exception as e:
                print(f"[ERROR] Failed to process {filename}: {e}")
    
    print(f"[INFO] Successfully loaded {face_count} known faces total.")
    return face_count

def eye_aspect_ratio(eye):
    """Calculate Eye Aspect Ratio for blink detection"""
    A = np.linalg.norm(eye[1] - eye[5])
    B = np.linalg.norm(eye[2] - eye[4])
    C = np.linalg.norm(eye[0] - eye[3])
    return (A + B) / (2.0 * C)

def smooth_ear(ear_history, new_ear, window_size=3):
    """Smooth EAR values to reduce noise"""
    ear_history.append(new_ear)
    if len(ear_history) > window_size:
        ear_history.pop(0)
    return sum(ear_history) / len(ear_history)

def process_frame_for_recognition(frame):
    """Process a single frame for face recognition"""
    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # Find faces and encodings
    face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations, num_jitters=2)
    
    results = []
    
    for i, ((top, right, bottom, left), face_encoding) in enumerate(zip(face_locations, face_encodings)):
        # Scale back up face locations
        top, right, bottom, left = top * 2, right * 2, bottom * 2, left * 2
        
        # Ensure coordinates are within frame bounds
        top = max(0, top)
        left = max(0, left)
        bottom = min(frame.shape[0], bottom)
        right = min(frame.shape[1], right)
        
        candidate_name = "Unknown"
        confidence = 0
        
        if len(known_face_encodings) > 0:
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)
            tolerance = 0.6
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=tolerance)
            
            if matches[best_match_index]:
                candidate_name = known_face_names[best_match_index]
                confidence = 1 - face_distances[best_match_index]
        
        results.append({
            'name': candidate_name,
            'confidence': float(confidence),
            'bbox': [int(left), int(top), int(right), int(bottom)],
            'is_verified': candidate_name in blinked_users if candidate_name != "Unknown" else False
        })
    
    return results

def detect_blink(frame, face_data):
    """Detect blink for a specific face"""
    global blink_counters, blinked_users, user_ear_history, verification_timestamps
    
    if predictor is None or detector is None:
        return False
    
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dlib_faces = detector(gray_frame, 0)
    
    candidate_name = face_data['name']
    left, top, right, bottom = face_data['bbox']
    
    # Find matching dlib face
    best_dlib_face = None
    best_overlap = 0
    
    for dlib_face in dlib_faces:
        dlib_left = dlib_face.left()
        dlib_top = dlib_face.top()
        dlib_right = dlib_face.right()
        dlib_bottom = dlib_face.bottom()
        
        # Calculate overlap
        overlap_left = max(left, dlib_left)
        overlap_top = max(top, dlib_top)
        overlap_right = min(right, dlib_right)
        overlap_bottom = min(bottom, dlib_bottom)
        
        if overlap_left < overlap_right and overlap_top < overlap_bottom:
            overlap_area = (overlap_right - overlap_left) * (overlap_bottom - overlap_top)
            face_area = (right - left) * (bottom - top)
            overlap_ratio = overlap_area / face_area if face_area > 0 else 0
            
            if overlap_ratio > best_overlap:
                best_overlap = overlap_ratio
                best_dlib_face = dlib_face
    
    # Perform blink detection
    if best_dlib_face is not None and best_overlap > 0.3:
        try:
            shape = predictor(gray_frame, best_dlib_face)
            coords = np.array([[shape.part(i).x, shape.part(i).y] for i in range(68)])
            
            # Extract eye coordinates
            leftEye = coords[42:48]
            rightEye = coords[36:42]
            
            # Calculate EAR
            left_ear = eye_aspect_ratio(leftEye)
            right_ear = eye_aspect_ratio(rightEye)
            ear = (left_ear + right_ear) / 2.0
            
            # Smooth EAR
            smoothed_ear = smooth_ear(user_ear_history[candidate_name], ear, window_size=1)
            
            # Blink detection
            if smoothed_ear < EYE_AR_THRESH:
                blink_counters[candidate_name] += 1
            else:
                if blink_counters[candidate_name] >= EYE_AR_CONSEC_FRAMES:
                    if candidate_name not in blinked_users:
                        with lock:
                            blinked_users.add(candidate_name)
                            verification_timestamps[candidate_name] = time.time()
                        print(f"[SUCCESS] ✓ Blink verified for {candidate_name}!")
                        return True
                blink_counters[candidate_name] = 0
        except Exception as e:
            print(f"[ERROR] Blink detection failed: {e}")
    
    return False

# Lifespan context manager (replaces deprecated on_event)
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    print("[INFO] Starting Face Recognition API...")
    
    # Create necessary directories
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    
    # Initialize dlib
    if not initialize_dlib():
        print("[WARNING] dlib not initialized - blink verification will be disabled")
    
    # Load known faces
    face_count = load_known_faces()
    print(f"[INFO] Loaded {face_count} known faces")
    print("[INFO] Face Recognition API started successfully!")
    
    yield  # App runs here
    
    # Shutdown
    print("[INFO] Shutting down Face Recognition API...")

# Create FastAPI app with lifespan
app = FastAPI(
    title="Face Recognition API", 
    version="1.0.0",
    description="Face Recognition API with Blink Verification for Voting Systems",
    lifespan=lifespan
)

# CORS middleware for web integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Endpoints

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "message": "Face Recognition API is running", 
        "status": "healthy",
        "version": "1.0.0"
    }

@app.get("/status")
async def get_status():
    """Get system status"""
    return {
        "known_faces_count": len(known_face_names),
        "known_faces": known_face_names,
        "verified_users": list(blinked_users),
        "dlib_available": predictor is not None,
        "timestamp": time.time()
    }

@app.post("/add_known_face")
async def add_known_face(name: str, file: UploadFile = File(...)):
    """Add a new known face to the system"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Save uploaded file
        filename = f"{name}.jpg"
        filepath = os.path.join(KNOWN_FACES_DIR, filename)
        
        with open(filepath, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Reload known faces
        face_count = load_known_faces()
        
        return {
            "message": f"Face for {name} added successfully",
            "total_known_faces": face_count,
            "filename": filename
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to add face: {str(e)}")

@app.post("/recognize_face")
async def recognize_face(file: UploadFile = File(...)):
    """Recognize faces in an uploaded image"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read and process image
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # Process frame for recognition
        results = process_frame_for_recognition(frame)
        
        return {
            "faces_detected": len(results),
            "faces": results,
            "timestamp": time.time()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recognition failed: {str(e)}")

@app.post("/verify_blink")
async def verify_blink(file: UploadFile = File(...)):
    """Verify blink for faces in an uploaded image"""
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    if predictor is None:
        raise HTTPException(status_code=503, detail="Blink verification not available - dlib not initialized")
    
    try:
        # Read and process image
        content = await file.read()
        nparr = np.frombuffer(content, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image format")
        
        # First recognize faces
        face_results = process_frame_for_recognition(frame)
        
        # Then check for blinks
        blink_results = []
        for face_data in face_results:
            if face_data['name'] != "Unknown":
                blink_detected = detect_blink(frame, face_data)
                blink_results.append({
                    "name": face_data['name'],
                    "blink_detected": blink_detected,
                    "is_verified": face_data['name'] in blinked_users,
                    "confidence": face_data['confidence']
                })
        
        return {
            "faces_processed": len(blink_results),
            "blink_results": blink_results,
            "verified_users": list(blinked_users),
            "timestamp": time.time()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Blink verification failed: {str(e)}")

@app.get("/verified_users")
async def get_verified_users():
    """Get list of verified users"""
    current_time = time.time()
    recently_verified = []
    
    for user in list(blinked_users):
        if user in verification_timestamps:
            time_since_verification = current_time - verification_timestamps[user]
            recently_verified.append({
                "name": user,
                "verified_at": verification_timestamps[user],
                "time_since_verification": time_since_verification
            })
    
    return {
        "verified_users": list(blinked_users),
        "recently_verified": recently_verified,
        "total_verified": len(blinked_users),
        "timestamp": current_time
    }

@app.post("/reset_verifications")
async def reset_verifications():
    """Reset all user verifications"""
    global blinked_users, blink_counters, user_ear_history, verification_timestamps
    
    with lock:
        blinked_users.clear()
        blink_counters.clear()
        user_ear_history.clear()
        verification_timestamps.clear()
    
    print("[INFO] All verifications reset!")
    return {
        "message": "All verifications reset successfully",
        "timestamp": time.time()
    }

@app.delete("/remove_known_face/{name}")
async def remove_known_face(name: str):
    """Remove a known face from the system"""
    try:
        # Try different extensions
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        filepath = None
        
        for ext in extensions:
            test_path = os.path.join(KNOWN_FACES_DIR, f"{name}{ext}")
            if os.path.exists(test_path):
                filepath = test_path
                break
        
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
            # Reload known faces
            face_count = load_known_faces()
            
            # Also remove from verified users if present
            with lock:
                blinked_users.discard(name)
                if name in blink_counters:
                    del blink_counters[name]
                if name in user_ear_history:
                    del user_ear_history[name]
                if name in verification_timestamps:
                    del verification_timestamps[name]
            
            return {
                "message": f"Face for {name} removed successfully",
                "total_known_faces": face_count,
                "removed_file": os.path.basename(filepath)
            }
        else:
            raise HTTPException(status_code=404, detail=f"Face for {name} not found")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to remove face: {str(e)}")

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy",
        "known_faces_loaded": len(known_face_names),
        "dlib_initialized": predictor is not None,
        "verified_users_count": len(blinked_users),
        "known_faces_directory_exists": os.path.exists(KNOWN_FACES_DIR),
        "predictor_file_exists": os.path.exists("shape_predictor_68_face_landmarks.dat"),
        "timestamp": time.time()
    }

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        port=8000,
        reload=True
    )