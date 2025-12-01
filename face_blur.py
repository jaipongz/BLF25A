import cv2
import numpy as np
import sys
import json
import base64
import traceback

def detect_and_blur_faces(image_data):
    """Detect faces in image and apply blur"""
    try:
        print("Starting face detection...", file=sys.stderr)
        
        # Decode base64 image
        if isinstance(image_data, str) and image_data.startswith('data:image'):
            header, image_data = image_data.split(',', 1)
            print(f"Image header: {header[:50]}...", file=sys.stderr)
        
        print(f"Image data length: {len(image_data)}", file=sys.stderr)
        img_bytes = base64.b64decode(image_data)
        print(f"Decoded bytes: {len(img_bytes)}", file=sys.stderr)
        
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            return {"error": "Could not decode image"}
        
        print(f"Image shape: {img.shape}", file=sys.stderr)
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        print(f"Gray shape: {gray.shape}", file=sys.stderr)
        
        # Load face detector
        haar_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        print(f"Looking for Haar cascade at: {haar_path}", file=sys.stderr)
        
        face_cascade = cv2.CascadeClassifier(haar_path)
        
        if face_cascade.empty():
            print("ERROR: Failed to load cascade classifier!", file=sys.stderr)
            return {"error": "Failed to load face detector"}
        
        print("Cascade loaded successfully", file=sys.stderr)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=6,
            minSize=(50, 50),
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        print(f"Faces detected: {len(faces)}", file=sys.stderr)
        
        # วาด bounding box สำหรับ debugging (สีเขียว)
        debug_img = img.copy()
        for (x, y, w, h) in faces:
            print(f"Face at: x={x}, y={y}, w={w}, h={h}", file=sys.stderr)
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Apply blur to each face
        blurred_img = img.copy()
        for (x, y, w, h) in faces:
            # Extract face region
            face_roi = img[y:y+h, x:x+w]
            
            # Apply Gaussian blur
            if face_roi.size > 0:
                ksize = max(51, min(w, h) // 4 * 2 + 1)  # ต้องเป็นเลขคี่
                print(f"Blurring face with kernel size: {ksize}", file=sys.stderr)
                blurred_face = cv2.GaussianBlur(face_roi, (ksize, ksize), 0)
                
                # Put blurred face back
                blurred_img[y:y+h, x:x+w] = blurred_face
        
        # Resize if too large
        height, width = blurred_img.shape[:2]
        max_size = 800
        if width > max_size or height > max_size:
            scale = max_size / max(width, height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            blurred_img = cv2.resize(blurred_img, (new_width, new_height))
            print(f"Resized to: {new_width}x{new_height}", file=sys.stderr)
        
        # Encode to JPEG
        _, buffer = cv2.imencode('.jpg', blurred_img, [
            cv2.IMWRITE_JPEG_QUALITY, 90
        ])
        
        processed_image = base64.b64encode(buffer).decode('utf-8')
        
        # แปลง numpy int32 เป็น Python int ก่อนส่งกลับ
        faces_list = []
        for (x, y, w, h) in faces:
            faces_list.append({
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h)
            })
        
        result = {
            "success": True,
            "processed_image": f"data:image/jpeg;base64,{processed_image}",
            "faces_detected": int(len(faces)),
            "debug_info": {
                "image_shape": [int(dim) for dim in img.shape],  # แปลง numpy array เป็น list
                "original_size": {"width": int(width), "height": int(height)},
                "processed_size": {"width": int(new_width), "height": int(new_height)},
                "faces": faces_list
            }
        }
        
        print(f"Returning result with {len(faces)} faces", file=sys.stderr)
        return result
        
    except Exception as e:
        error_msg = f"Error: {str(e)}\n{traceback.format_exc()}"
        print(error_msg, file=sys.stderr)
        return {"error": str(e), "details": traceback.format_exc()}

if __name__ == "__main__":
    # Read from stdin when called by Node.js
    input_data = sys.stdin.read() if not sys.argv[1:] else sys.argv[1]
    
    if not input_data:
        print(json.dumps({"error": "No input data provided"}))
        sys.exit(1)
    
    try:
        data = json.loads(input_data)
        image_data = data.get('image')
        
        if not image_data:
            print(json.dumps({"error": "No image data in request"}))
            sys.exit(1)
        
        # เรียกใช้ face blur function
        result = detect_and_blur_faces(image_data)
        
        # แปลงผลลัพธ์เป็น JSON ด้วย default handler
        class NumpyEncoder(json.JSONEncoder):
            def default(self, obj):
                if isinstance(obj, (np.integer, np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return super().default(obj)
        
        output_json = json.dumps(result, cls=NumpyEncoder)
        print(output_json)
        
    except json.JSONDecodeError as e:
        print(json.dumps({"error": f"Invalid JSON input: {str(e)}"}))
    except Exception as e:
        print(json.dumps({"error": f"Processing error: {str(e)}"}))