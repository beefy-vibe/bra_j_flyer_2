#!/usr/bin/env python3
from flask import Flask, request, jsonify
import os

app = Flask(__name__)

@app.route('/')
def home():
    return '''
    <!DOCTYPE html>
    <html>
    <head><title>Ultra Simple Upload Test</title></head>
    <body>
        <h1>Upload Test</h1>
        <input type="file" id="fileInput" multiple>
        <button onclick="uploadFiles()">Upload</button>
        <div id="status"></div>

        <script>
        function uploadFiles() {
            const input = document.getElementById('fileInput');
            const status = document.getElementById('status');

            if (input.files.length === 0) {
                status.innerHTML = 'Please select files first';
                return;
            }

            const formData = new FormData();
            for (let file of input.files) {
                formData.append('files', file);
            }

            status.innerHTML = 'Uploading...';

            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                status.innerHTML = 'Success: ' + JSON.stringify(data, null, 2);
            })
            .catch(error => {
                status.innerHTML = 'Error: ' + error;
            });
        }
        </script>
    </body>
    </html>
    '''

@app.route('/upload', methods=['POST'])
def upload():
    print("=== UPLOAD REQUEST ===")
    print(f"Method: {request.method}")
    print(f"Content-Type: {request.content_type}")
    print(f"Files in request: {list(request.files.keys())}")

    if 'files' not in request.files:
        print("ERROR: No 'files' key found")
        return jsonify({'error': 'No files found'})

    files = request.files.getlist('files')
    print(f"Number of files: {len(files)}")

    saved_files = []

    # Ensure uploads directory exists
    os.makedirs('uploads', exist_ok=True)

    for i, file in enumerate(files):
        print(f"File {i}: {file.filename}")

        if file.filename:
            filename = f"test_{i}_{file.filename}"
            filepath = os.path.join('uploads', filename)

            try:
                file.save(filepath)
                print(f"Saved: {filepath}")
                saved_files.append(filename)
            except Exception as e:
                print(f"Error saving {filename}: {e}")

    print(f"=== SAVED {len(saved_files)} FILES ===")

    return jsonify({
        'success': True,
        'files_saved': len(saved_files),
        'filenames': saved_files
    })

if __name__ == '__main__':
    print("Starting ultra simple test on http://localhost:5000")
    app.run(debug=True, port=5000)
