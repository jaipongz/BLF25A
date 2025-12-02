import cv2
import numpy as np
import sys
import json
import base64
import traceback
import os
import urllib.request
import time

# --- Configuration ---
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

YUNET_MODEL_PATH = os.path.join(MODEL_DIR, 'face_detection_yunet_2023mar.onnx')
YUNET_MODEL_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'

# Cache detector
_yunet_detector = None

def download_yunet_model():
    """Auto-download YuNet model if not exists"""
    if not os.path.exists(YUNET_MODEL_PATH):
        print(f"Downloading YuNet model from GitHub...", file=sys.stderr)
        try:
            urllib.request.urlretrieve(YUNET_MODEL_URL, YUNET_MODEL_PATH)
            print(f"Model downloaded to {YUNET_MODEL_PATH}", file=sys.stderr)
        except Exception as e:
            print(f"Failed to download model: {e}", file=sys.stderr)
            raise RuntimeError(f"Cannot download YuNet model. Please download manually from:\n{YUNET_MODEL_URL}")
    return YUNET_MODEL_PATH

def load_yunet_detector(input_size=(320, 320)):
    """
    Load YuNet face detector (fp32)
    Requires OpenCV >= 4.5.4
    """
    global _yunet_detector
    
    # Check OpenCV version
    if not hasattr(cv2, 'FaceDetectorYN'):
        raise ImportError(
            f"OpenCV version {cv2.__version__} is too old.\n"
            "YuNet requires OpenCV >= 4.5.4\n"
            "Install with: pip install --upgrade opencv-python"
        )

    if _yunet_detector is None:
        # Auto-download if needed
        model_path = download_yunet_model()
        
        print(f"Loading YuNet model from {model_path}...", file=sys.stderr)
        try:
            _yunet_detector = cv2.FaceDetectorYN.create(
                model=model_path,
                config="",
                input_size=input_size,
                score_threshold=0.6,  # confidence threshold (0.5-0.9)
                nms_threshold=0.3,    # overlap threshold
                top_k=5000,
                backend_id=cv2.dnn.DNN_BACKEND_OPENCV,
                target_id=cv2.dnn.DNN_TARGET_CPU
            )
            print(f"YuNet loaded successfully", file=sys.stderr)
        except Exception as e:
            print(f"Failed to load YuNet: {e}", file=sys.stderr)
            raise
            
    return _yunet_detector

def detect_faces_yunet(img):
    """
    Detect faces using YuNet
    Returns list of (x, y, w, h)
    """
    h, w = img.shape[:2]
    
    # Optimize: resize if image is too large
    scale = 1.0
    max_dim = 1200
    
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img_detect = cv2.resize(img, (new_w, new_h))
    else:
        img_detect = img
        new_w, new_h = w, h
    
    # Load detector
    detector = load_yunet_detector(input_size=(new_w, new_h))
    detector.setInputSize((new_w, new_h))
    
    # Detect faces
    _, faces = detector.detect(img_detect)
    
    result_boxes = []
    if faces is not None:
        for face in faces:
            # Extract bounding box (first 4 values)
            box = list(map(int, face[:4]))
            x, y, w_box, h_box = box
            
            # Scale back to original image size
            if scale != 1.0:
                x, y = int(x/scale), int(y/scale)
                w_box, h_box = int(w_box/scale), int(h_box/scale)
            
            # Bounds check
            x = max(0, x)
            y = max(0, y)
            w_box = min(w - x, w_box)
            h_box = min(h - y, h_box)
            
            if w_box > 0 and h_box > 0:
                result_boxes.append((x, y, w_box, h_box))
                
    return result_boxes

def detect_and_blur_faces(image_data, blur_strength='auto'):
    """
    Detect faces and apply Gaussian blur
    
    Args:
        image_data: base64 encoded image
        blur_strength: 'light', 'medium', 'strong', or 'auto'
    
    Returns:
        dict with processed image and metadata
    """
    try:
        print(f"Starting face detection with YuNet...", file=sys.stderr)
        
        # 1. Decode base64 image
        if isinstance(image_data, str) and image_data.startswith('data:image'):
            header, image_data = image_data.split(',', 1)
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"error": "Could not decode image"}
        
        original_height, original_width = img.shape[:2]
        
        # 2. Detect faces with timing
        start_time = time.time()
        faces = detect_faces_yunet(img)
        detection_time = (time.time() - start_time) * 1000  # ms
        
        print(f"Detected {len(faces)} faces in {detection_time:.1f}ms", file=sys.stderr)

        # 3. Apply blur to each face
        blurred_img = img.copy()
        
        for (x, y, w, h) in faces:
            face_roi = img[y:y+h, x:x+w]
            if face_roi.size == 0:
                continue
            
            # Calculate blur kernel size based on face size
            if blur_strength == 'auto':
                ksize = max(23, min(w, h) // 5 * 2 + 1)
            elif blur_strength == 'light':
                ksize = max(15, min(w, h) // 8 * 2 + 1)
            elif blur_strength == 'medium':
                ksize = max(31, min(w, h) // 4 * 2 + 1)
            elif blur_strength == 'strong':
                ksize = max(51, min(w, h) // 3 * 2 + 1)
            else:
                ksize = 31  # default
            
            # Apply Gaussian blur
            blurred_face = cv2.GaussianBlur(face_roi, (ksize, ksize), 0)
            blurred_img[y:y+h, x:x+w] = blurred_face
        
        # 4. Resize if image is too large (for output optimization)
        height, width = blurred_img.shape[:2]
        processed_width, processed_height = width, height
        max_output_size = 1200
        
        if width > max_output_size or height > max_output_size:
            scale = max_output_size / max(width, height)
            processed_width = int(width * scale)
            processed_height = int(height * scale)
            blurred_img = cv2.resize(blurred_img, (processed_width, processed_height))
        
        # 5. Encode to JPEG
        _, buffer = cv2.imencode('.jpg', blurred_img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        processed_image_b64 = base64.b64encode(buffer).decode('utf-8')
        
        # Prepare result
        faces_list = [{"x": x, "y": y, "w": w, "h": h} for (x, y, w, h) in faces]

        return {
            "success": True,
            "processed_image": f"data:image/jpeg;base64,{processed_image_b64}",
            "faces_detected": len(faces),
            "detection_time_ms": round(detection_time, 2),
            "debug_info": {
                "detector": "YuNet (fp32)",
                "opencv_version": cv2.__version__,
                "original_size": {"width": original_width, "height": original_height},
                "processed_size": {"width": processed_width, "height": processed_height},
                "blur_strength": blur_strength,
                "faces": faces_list
            }
        }
        
    except Exception as e:
        error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
        print(error_msg, file=sys.stderr)
        return {"error": str(e), "details": traceback.format_exc()}

if __name__ == "__main__":
    # Display OpenCV version
    print(f"OpenCV version: {cv2.__version__}", file=sys.stderr)
    
    # Read input from stdin or command line
    input_data = sys.stdin.read() if not sys.argv[1:] else sys.argv[1]
    
    if not input_data:
        print(json.dumps({"error": "No input data provided"}))
        sys.exit(1)
    
    try:
        data = json.loads(input_data)
        image_data = data.get('image')
        blur_strength = data.get('blur_strength', 'auto')
        
        if not image_data:
            print(json.dumps({"error": "No image data in request"}))
            sys.exit(1)
        
        result = detect_and_blur_faces(image_data, blur_strength)
        
        # Custom JSON encoder for numpy types
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer, np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)
        
        print(json.dumps(result, cls=NumpyEncoder))
        
    except Exception as e:
        print(json.dumps({"error": f"Processing error: {str(e)}"}))