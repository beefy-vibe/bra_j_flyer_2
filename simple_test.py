#!/usr/bin/env python3
from flask import Flask, request, jsonify, render_template_string
import os

app = Flask(__name__)

# Simple HTML with upload form
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Simple Upload Test</title>
</head>
<body>
    <h1>Upload Test</h1>
    <form action="/upload" method="post" enctype="multipart/form-data">
        <input type="file" name="files" multiple>
        <input type="submit" value="Upload">
    </form>

    <div id="result"></div>

    <script>
        // Test with JavaScript upload
        function testUpload() {
            const fileInput = document.querySelector('input[type="file"]');
            const formData = new FormData();

            for (let file of fileInput.files) {
                formData.append('files', file);
            }

            fetch('/upload', {
                method: 'POST',
                body: formData
            })
            .then(response => response.json())
            .then(data => {
                document.getElementById('result').innerHTML = '<pre>' + JSON.stringify(data, null, 2) + '</pre>';
            })
            .catch(error => {
                document.getElementById('result').innerHTML = '<p style="color: red;">Error: ' + error + '</p>';
            });
        }

        // Auto-upload when files selected
        document.querySelector('input[type="file"]').addEventListener('change', testUpload);
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/upload', methods=['POST'])
def upload():
    print(f"Upload request received!")
    print(f"Request method: {request.method}")
    print(f"Request files: {request.files}")
    print(f"Files keys: {list(request.files.keys())}")

    if 'files' not in request.files:
        return jsonify({'error': 'No files key found', 'available_keys': list(request.files.keys())})

    files = request.files.getlist('files')
    print(f"Found {len(files)} files")

    results = []
    for file in files:
        print(f"Processing: {file.filename}, size: {file.content_length}")
        if file.filename:
            # Create uploads directory if it doesn't exist
            os.makedirs('uploads', exist_ok=True)

            # Save file
            filepath = os.path.join('uploads', file.filename)
            file.save(filepath)

            results.append({
                'filename': file.filename,
                'saved': True,
                'path': filepath,
                'size': os.path.getsize(filepath)
            })
            print(f"Saved: {filepath}")
        else:
            results.append({'filename': 'unknown', 'saved': False, 'error': 'No filename'})

    return jsonify({
        'success': True,
        'files_processed': len(files),
        'results': results
    })

if __name__ == '__main__':
    print("Starting simple upload test server...")
    print("Visit http://localhost:5003")
    app.run(debug=True, host='0.0.0.0', port=5003)
