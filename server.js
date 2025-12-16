const express = require('express');
const multer = require('multer');
const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(express.json());
app.use(express.static('public'));

// Configure multer for file uploads
const storage = multer.memoryStorage();
const upload = multer({
  storage: storage,
  limits: {
    fileSize: 10 * 1024 * 1024, // 10MB limit
  },
  fileFilter: (req, file, cb) => {
    if (file.mimetype.startsWith('image/')) {
      cb(null, true);
    } else {
      cb(new Error('Only image files are allowed!'), false);
    }
  }
});

// Convert image buffer to base64
function bufferToBase64(buffer, mimetype) {
  return `data:${mimetype};base64,${buffer.toString('base64')}`;
}

// Call Python face blur script
function processImageWithPython(imageData) {
    return new Promise((resolve, reject) => {
      // ใช้ python3 แทน python
      const pythonCommand = process.platform === 'win32' ? 'python' : 'python3';
      
      console.log(`Running Python command: ${pythonCommand}`);
      console.log(`Python script path: ${path.join(__dirname, 'face_blur.py')}`);
      
      const pythonProcess = spawn(pythonCommand, [path.join(__dirname, 'face_blur.py')], {
        stdio: ['pipe', 'pipe', 'pipe']
      });
      
      let result = '';
      let errorOutput = '';
      
      pythonProcess.stdout.on('data', (data) => {
        const dataStr = data.toString();
        // console.log('Python stdout:', dataStr);
        result += dataStr;
      });
      
      pythonProcess.stderr.on('data', (data) => {
        const errorStr = data.toString();
        // console.error('Python stderr:', errorStr);
        errorOutput += errorStr;
      });
      
      pythonProcess.on('error', (err) => {
        console.error('Failed to start Python process:', err);
        reject(new Error(`Failed to start Python: ${err.message}`));
      });
      
      pythonProcess.on('close', (code) => {
        // console.log(`Python process exited with code: ${code}`);
        // console.log(`Full stdout: ${result}`);
        // console.log(`Full stderr: ${errorOutput}`);
        
        if (code === 0) {
          try {
            // ลอง trim และหา JSON ใน output
            const trimmedResult = result.trim();
            
            // ลองหา JSON object ใน output (เผื่อมี debug print มาก่อน)
            const jsonMatch = trimmedResult.match(/\{.*\}/s);
            const jsonString = jsonMatch ? jsonMatch[0] : trimmedResult;
            
            // console.log('Trying to parse JSON:', jsonString.substring(0, 200) + '...');
            
            const parsedResult = JSON.parse(jsonString);
            resolve(parsedResult);
          } catch (e) {
            // console.error('Failed to parse Python output:', e.message);
            // console.error('Raw output was:', result);
            reject(new Error(`Failed to parse Python script output: ${e.message}. Raw: ${result.substring(0, 200)}...`));
          }
        } else {
          reject(new Error(`Python process failed with code ${code}: ${errorOutput}`));
        }
      });
      
      // Send image data to Python process
      try {
        const inputData = JSON.stringify({ 
          image: imageData.substring(0, 100) + '...' // Send only part for testing
        });
        // console.log('Sending input to Python (truncated):', inputData.substring(0, 200) + '...');
        
        // ส่งทั้งภาพจริง
        const fullInputData = JSON.stringify({ image: imageData });
        pythonProcess.stdin.write(fullInputData);
        pythonProcess.stdin.end();
      } catch (err) {
        console.error('Failed to write to Python stdin:', err);
        reject(new Error('Failed to write to Python stdin: ' + err.message));
      }
    });
  }

// Routes
app.post('/api/blur-faces', upload.single('image'), async (req, res) => {
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No image file provided' });
    }

    // Convert uploaded image to base64
    const imageBase64 = bufferToBase64(req.file.buffer, req.file.mimetype);
    
    // Process with Python
    const result = await processImageWithPython(imageBase64);
    
    if (result.error) {
      return res.status(500).json({ error: result.error });
    }
    
    res.json({
      success: true,
      processedImage: result.processed_image,
      facesDetected: result.faces_detected
    });
    
  } catch (error) {
    console.error('Error processing image:', error);
    res.status(500).json({ error: 'Internal server error' });
  }
});

app.get('/', (req, res) => {
  res.sendFile(path.join(__dirname, 'public', 'index.html'));
});

app.listen(PORT, () => {
  console.log(`Server running on http://localhost:${PORT}`);
});