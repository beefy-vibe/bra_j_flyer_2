from flask import Flask, request, render_template, jsonify, send_from_directory
import os
from werkzeug.utils import secure_filename
import uuid
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
import json
import base64
from flyer_generator import FlyerGenerator, convert_identification_to_items, create_image_mapping

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'tiff', 'webp'}
MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create upload directory if it doesn't exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Initialize OpenAI client
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

# Initialize Flyer Generator
flyer_generator = None
try:
    flyer_generator = FlyerGenerator(
        api_key=os.getenv('OPENAI_API_KEY'),
        template_dir="bra_template",
        samples_dir="samples"
    )
    print("✅ Flyer Generator initialized successfully")
except Exception as e:
    print(f"❌ Failed to initialize Flyer Generator: {e}")

# Store identification results in memory (in production, use a proper database)
identification_results = {}

def allowed_file(filename):
    """Check if the uploaded file has an allowed extension"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def encode_image_to_base64(image_path):
    """Convert image to base64 for OpenAI API"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def identify_hardware_item(image_path, filename):
    """Use OpenAI Vision API to identify hardware items in the image"""
    try:
        # Encode image to base64
        base64_image = encode_image_to_base64(image_path)

        # Get image file extension for MIME type
        file_extension = filename.lower().split('.')[-1]
        mime_type = f"image/{file_extension}" if file_extension != 'jpg' else "image/jpeg"

        # Prepare the message for OpenAI
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": """Analyze this image and identify all hardware items/tools visible.
                        Please provide your response in JSON format with the following structure:
                        {
                            "items": [
                                {
                                    "name": "item name",
                                    "category": "category (e.g., hand tools, power tools, fasteners, etc.)",
                                    "confidence": "confidence level (high/medium/low)",
                                    "description": "brief description"
                                }
                            ],
                            "total_items": number_of_items,
                            "image_quality": "assessment of image quality for identification"
                        }

                        Focus on hardware store items like tools, screws, bolts, drill bits, hammers, wrenches, etc.
                        Be specific with item names when possible."""
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}",
                            "detail": "high"
                        }
                    }
                ]
            }
        ]

        # Call OpenAI API
        response = client.chat.completions.create(
            model="gpt-4o",  # Using GPT-4 Vision
            messages=messages,
            max_tokens=1000,
            temperature=0.1
        )

        # Parse the response
        response_text = response.choices[0].message.content or ""

        # Try to extract JSON from the response
        try:
            # Find JSON in the response (in case there's extra text)
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            if start_idx != -1 and end_idx != 0:
                json_str = response_text[start_idx:end_idx]
                result = json.loads(json_str)
            else:
                # Fallback: create a simple structure
                result = {
                    "items": [{"name": "Unknown hardware item", "category": "general", "confidence": "low", "description": response_text[:100]}],
                    "total_items": 1,
                    "image_quality": "processed"
                }
        except json.JSONDecodeError:
            # Fallback if JSON parsing fails
            result = {
                "items": [{"name": "Hardware item", "category": "general", "confidence": "low", "description": response_text[:100]}],
                "total_items": 1,
                "image_quality": "processed"
            }

        return {
            "success": True,
            "result": result,
            "raw_response": response_text
        }

    except Exception as e:
        return {
            "success": False,
            "error": str(e),
            "result": {
                "items": [],
                "total_items": 0,
                "image_quality": "error"
            }
        }

@app.route('/')
def index():
    """Main page with drag and drop interface"""
    print("🏠 Index page requested")
    return render_template('index.html')

@app.route('/test')
def test():
    """Test endpoint to verify server is working"""
    print("🧪 Test endpoint called")
    return jsonify({'status': 'working', 'message': 'Server is responding'})

@app.route('/upload', methods=['POST'])
def upload_files():
    """Handle multiple file uploads"""
    print("📤 Upload request received")
    print(f"Request files keys: {list(request.files.keys())}")
    print(f"Request form keys: {list(request.form.keys())}")
    print(f"Request content type: {request.content_type}")
    print(f"Request content length: {request.content_length}")

    if 'files' not in request.files:
        print("❌ No 'files' key in request.files")
        return jsonify({'error': 'No files provided'}), 400

    files = request.files.getlist('files')
    print(f"📁 Found {len(files)} files in request")
    uploaded_files = []
    errors = []

    for file in files:
        print(f"🔍 Processing file: {file.filename}")
        if not file.filename or file.filename == '':
            print("❌ Empty filename")
            errors.append('Empty filename provided')
            continue

        if not allowed_file(file.filename):
            print(f"❌ File type not allowed: {file.filename}")
            errors.append(f'File type not allowed: {file.filename}')
            continue

        # Generate unique filename to prevent conflicts
        filename = secure_filename(file.filename)
        unique_filename = f"{uuid.uuid4()}_{filename}"
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)

        try:
            print(f"💾 Saving file to: {file_path}")
            file.save(file_path)
            print(f"✅ File saved successfully: {unique_filename}")
            uploaded_files.append({
                'original_name': filename,
                'stored_name': unique_filename,
                'file_path': file_path,
                'upload_time': datetime.now().isoformat()
            })
        except Exception as e:
            print(f"❌ Failed to save {filename}: {str(e)}")
            errors.append(f'Failed to save {filename}: {str(e)}')

    result = {
        'success': len(uploaded_files) > 0,
        'uploaded_files': uploaded_files,
        'errors': errors,
        'total_uploaded': len(uploaded_files)
    }
    print(f"📤 Upload response: {result}")
    response = jsonify(result)
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
    response.headers.add('Access-Control-Allow-Methods', 'POST')
    return response

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """Serve uploaded files"""
    print(f"📁 File requested: {filename}")
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    print(f"📁 File path: {file_path}")
    print(f"📁 File exists: {os.path.exists(file_path)}")
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/files')
def list_files():
    """List all uploaded files"""
    try:
        files = []
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            if allowed_file(filename):
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file_stats = os.stat(file_path)
                files.append({
                    'filename': filename,
                    'size': file_stats.st_size,
                    'modified': datetime.fromtimestamp(file_stats.st_mtime).isoformat()
                })
        return jsonify({'files': files})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/clear')
def clear_uploads():
    """Clear all uploaded files"""
    try:
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            os.remove(file_path)
        return jsonify({'message': 'All files cleared successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/identify', methods=['POST'])
def identify_items():
    """Identify items in all uploaded images using OpenAI Vision API"""
    try:
        # Get list of uploaded files
        files = []
        for filename in os.listdir(app.config['UPLOAD_FOLDER']):
            if allowed_file(filename):
                files.append(filename)

        if not files:
            return jsonify({'error': 'No files to identify'}), 400

        results = {}
        total_items_found = 0
        successful_identifications = 0
        total_tokens_used = 0

        # Process each file
        for filename in files:
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            identification = identify_hardware_item(file_path, filename)

            results[filename] = identification
            if identification['success']:
                total_items_found += identification['result']['total_items']
                successful_identifications += 1

        # Create all_items list for easy access
        all_items = []
        for filename, result in results.items():
            if result['success'] and result['result']['items']:
                for item in result['result']['items']:
                    item['source_image'] = filename
                    all_items.append(item)

        # Store results globally
        global identification_results
        identification_results = {
            'results': results,
            'all_items': all_items,
            'summary': {
                'total_images_processed': len(files),
                'total_items_found': total_items_found,
                'successful_identifications': successful_identifications,
                'total_tokens_used': total_tokens_used
            }
        }

        return jsonify({
            'success': True,
            'results': results,
            'all_items': all_items,
            'summary': identification_results['summary']
        })

    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/identification-results')
def get_identification_results():
    """Get the latest identification results"""
    if not identification_results:
        return jsonify({'error': 'No identification results available'}), 404

    return jsonify(identification_results)

@app.route('/items')
def get_all_items():
    """Get all identified items in a simplified format"""
    if not identification_results:
        return jsonify({'error': 'No identification results available'}), 404

    return jsonify({
        'items': identification_results.get('all_items', []),
        'total_count': len(identification_results.get('all_items', []))
    })

@app.route('/generate-flyer', methods=['POST'])
def generate_flyer():
    """Generate a flyer from identified items"""
    global identification_results

    if not flyer_generator:
        return jsonify({'error': 'Flyer generator not initialized. Check your API key.'}), 500

    if not identification_results:
        return jsonify({'error': 'No identification results available. Please identify items first.'}), 400

    try:
        print("🎨 Starting flyer generation...")

        # Convert identification results to hardware items
        items = convert_identification_to_items(identification_results)

        if not items:
            return jsonify({'error': 'No items found to create flyer'}), 400

        print(f"📦 Found {len(items)} items for flyer")

        # Create image mapping from uploaded files
        # We need to get uploaded files info from the identification results
        uploaded_files_info = []
        if 'results' in identification_results:
            # Get the original uploaded files list
            uploaded_files = []
            for filename in os.listdir(app.config['UPLOAD_FOLDER']):
                if allowed_file(filename):
                    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    uploaded_files_info.append({
                        'stored_name': filename,
                        'file_path': file_path
                    })

        image_mapping = create_image_mapping(uploaded_files_info)
        print(f"🖼️ Created image mapping for {len(image_mapping)} files")

        # Generate the flyer
        flyer_result = flyer_generator.generate_complete_flyer(items, image_mapping)

        if flyer_result['success']:
            return jsonify({
                'success': True,
                'flyer_path': flyer_result['flyer_path'],
                'content': flyer_result['content'],
                'items_count': flyer_result['items_count'],
                'generated_at': flyer_result['generated_at']
            })
        else:
            return jsonify({
                'success': False,
                'error': flyer_result['error']
            }), 500

    except Exception as e:
        print(f"❌ Error in flyer generation: {e}")
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/generated_flyers/<filename>')
def generated_flyer(filename):
    """Serve generated flyer files"""
    return send_from_directory('generated_flyers', filename)

@app.route('/debug-boxes')
def debug_boxes():
    """Debug endpoint to test ITEM box detection on template"""
    if not flyer_generator:
        return jsonify({'error': 'Flyer generator not initialized'}), 500

    try:
        template_path = os.path.join('bra_template', 'bra_template.png')
        if not os.path.exists(template_path):
            return jsonify({'error': 'Template not found'}), 404

        # Detect boxes
        detected_boxes_dict = flyer_generator.detect_boxes(template_path)

        # Create debug image
        debug_path = 'debug_detected_boxes.png'
        flyer_generator.debug_save_detected_boxes(template_path, detected_boxes_dict, debug_path)

        item_boxes = detected_boxes_dict.get('item_boxes', [])
        qr_boxes = detected_boxes_dict.get('qr_boxes', [])

        return jsonify({
            'success': True,
            'item_boxes_found': len(item_boxes),
            'qr_boxes_found': len(qr_boxes),
            'item_boxes': item_boxes,
            'qr_boxes': qr_boxes,
            'debug_image': debug_path,
            'template_path': template_path
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/debug_detected_boxes.png')
def debug_image():
    """Serve debug image"""
    return send_from_directory('.', 'debug_detected_boxes.png')

@app.route('/toggle-layout-mode')
def toggle_layout_mode():
    """Toggle between dynamic and static layout modes"""
    if not flyer_generator:
        return jsonify({'error': 'Flyer generator not initialized'}), 500

    try:
        # Toggle the layout mode
        flyer_generator.use_dynamic_layout = not flyer_generator.use_dynamic_layout

        mode = "dynamic" if flyer_generator.use_dynamic_layout else "static"
        template = "bra_template_empty.png" if flyer_generator.use_dynamic_layout else "bra_template.png"

        return jsonify({
            'success': True,
            'mode': mode,
            'template': template,
            'message': f'Layout mode switched to {mode}'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/layout-status')
def layout_status():
    """Get current layout mode status"""
    if not flyer_generator:
        return jsonify({'error': 'Flyer generator not initialized'}), 500

    try:
        mode = "dynamic" if flyer_generator.use_dynamic_layout else "static"
        template = "bra_template_empty.png" if flyer_generator.use_dynamic_layout else "bra_template.png"

        blank_exists = os.path.exists(flyer_generator.blank_template_path) if hasattr(flyer_generator, 'blank_template_path') else False

        return jsonify({
            'success': True,
            'mode': mode,
            'template': template,
            'blank_template_exists': blank_exists,
            'blank_template_path': getattr(flyer_generator, 'blank_template_path', 'Not set')
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

if __name__ == '__main__':
    print("✅ Starting Hardware Flyer Generator...")
    print(f"✅ Upload folder: {UPLOAD_FOLDER}")
    print(f"✅ Upload folder exists: {os.path.exists(UPLOAD_FOLDER)}")
    print(f"✅ Upload folder writable: {os.access(UPLOAD_FOLDER, os.W_OK)}")

    # Create generated_flyers directory
    os.makedirs('generated_flyers', exist_ok=True)
    print("✅ Generated flyers folder ready")

    if os.getenv('OPENAI_API_KEY'):
        print("✅ OpenAI API key found")
    else:
        print("❌ OpenAI API key not found - please check your .env file")
    app.run(debug=True, host='0.0.0.0', port=5002)
