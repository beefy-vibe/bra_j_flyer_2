#!/usr/bin/env python3
import requests
import os

def test_upload():
    """Test the upload functionality"""

    # Check if server is running
    try:
        response = requests.get('http://localhost:5002')
        print("✅ Server is running")
        print(f"Response status: {response.status_code}")
    except requests.exceptions.ConnectionError:
        print("❌ Server is not running on port 5002")
        return

    # Create a test file
    test_file_path = 'test_image.txt'
    with open(test_file_path, 'w') as f:
        f.write('This is a test file content')

    print(f"📁 Created test file: {test_file_path}")

    try:
        # Test upload
        with open(test_file_path, 'rb') as f:
            files = {'files': ('test_image.jpg', f, 'image/jpeg')}
            print("📤 Sending upload request...")

            response = requests.post('http://localhost:5002/upload', files=files)

            print(f"Response status code: {response.status_code}")
            print(f"Response headers: {dict(response.headers)}")

            if response.status_code == 200:
                data = response.json()
                print("✅ Upload successful!")
                print(f"Response data: {data}")
            else:
                print(f"❌ Upload failed with status {response.status_code}")
                print(f"Response text: {response.text}")

    except Exception as e:
        print(f"❌ Error during upload: {e}")
    finally:
        # Clean up test file
        if os.path.exists(test_file_path):
            os.remove(test_file_path)
            print(f"🗑️ Cleaned up test file: {test_file_path}")

def check_uploads_folder():
    """Check the uploads folder"""
    uploads_dir = 'uploads'
    print(f"\n📂 Checking uploads folder: {uploads_dir}")
    print(f"Exists: {os.path.exists(uploads_dir)}")
    print(f"Is directory: {os.path.isdir(uploads_dir)}")
    print(f"Writable: {os.access(uploads_dir, os.W_OK)}")

    if os.path.exists(uploads_dir):
        files = os.listdir(uploads_dir)
        print(f"Files in uploads folder: {files}")
    else:
        print("Uploads folder does not exist!")

if __name__ == '__main__':
    print("🧪 Testing upload functionality...\n")
    check_uploads_folder()
    test_upload()
