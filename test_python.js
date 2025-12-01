const { spawn } = require('child_process');
const path = require('path');
const fs = require('fs');

// อ่านรูปภาพทดสอบ
const testImage = fs.readFileSync('test_face.jpg');
const imageBase64 = `data:image/jpeg;base64,${testImage.toString('base64')}`;

// สร้าง input data
const inputData = JSON.stringify({ image: imageBase64 });

console.log('Testing Python script...');

const pythonProcess = spawn('python3', [path.join(__dirname, 'face_blur.py')]);

pythonProcess.stdin.write(inputData);
pythonProcess.stdin.end();

pythonProcess.stdout.on('data', (data) => {
  console.log('STDOUT:', data.toString());
});

pythonProcess.stderr.on('data', (data) => {
  console.error('STDERR:', data.toString());
});

pythonProcess.on('close', (code) => {
  console.log(`Python exited with code: ${code}`);
});