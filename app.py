from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os, datetime, base64, requests
from dotenv import load_dotenv
import re

# Load environment variables from .env file
load_dotenv()

app = Flask(__name__, static_url_path='/uploads', static_folder='uploads')
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Multiple AI API Keys from environment variables
AI_APIS = [
    {
        "name": "OpenAI GPT-4 Vision",
        "type": "openai",
        "api_key": os.getenv("OPENAI_API_KEY"),
        "endpoint": "https://api.openai.com/v1/chat/completions",
        "model": "gpt-4-vision-preview",
        "enabled": os.getenv("OPENAI_ENABLED", "true").lower() == "true"
    },
    {
        "name": "Google Gemini Vision",
        "type": "gemini",
        "api_key": os.getenv("GEMINI_API_KEY"),
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent",
        "enabled": os.getenv("GEMINI_ENABLED", "true").lower() == "true"
    },
    {
        "name": "Anthropic Claude",
        "type": "claude",
        "api_key": os.getenv("CLAUDE_API_KEY"),
        "endpoint": "https://api.anthropic.com/v1/messages",
        "model": "claude-3-5-sonnet-20241022",
        "enabled": os.getenv("CLAUDE_ENABLED", "true").lower() == "true"
    },
    {
        "name": "Google Cloud Vision",
        "type": "google_vision",
        "api_key": os.getenv("GOOGLE_CLOUD_API_KEY"),
        "endpoint": "https://vision.googleapis.com/v1/images:annotate",
        "enabled": os.getenv("GOOGLE_VISION_ENABLED", "true").lower() == "true"
    },
    {
        "name": "Azure Computer Vision",
        "type": "azure",
        "api_key": os.getenv("AZURE_API_KEY"),
        "endpoint": os.getenv("AZURE_ENDPOINT", "https://your-resource.cognitiveservices.azure.com/vision/v3.2/ocr"),
        "enabled": os.getenv("AZURE_ENABLED", "false").lower() == "true"
    }
]

# Filter only enabled APIs with valid keys
AI_APIS = [api for api in AI_APIS if api["enabled"] and api["api_key"]]

latest_image_data = {}
api_usage_stats = {api["name"]: {"success": 0, "failed": 0, "last_used": None} for api in AI_APIS}

def encode_image_to_base64(image_path):
    """Convert image to base64"""
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def extract_correct_answer(text):
    """Extract correct answer from AI response"""
    # Look for patterns like "Correct answer: B" or "Answer: C"
    patterns = [
        r'correct answer[:\s]+([A-D])',
        r'answer[:\s]+([A-D])',
        r'\b([A-D])\s+is\s+correct',
        r'option\s+([A-D])\s+is\s+correct'
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return match.group(1).upper()

    # Default to A if not found
    return "A"

def call_openai_vision(image_path, api_config):
    """OpenAI GPT-4 Vision API"""
    try:
        base64_image = encode_image_to_base64(image_path)

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_config['api_key']}"
        }

        payload = {
            "model": api_config['model'],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Extract all text from this image. If it's a multiple choice question, identify the question and options A, B, C, D clearly. Also provide the correct answer."
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                }
            ],
            "max_tokens": 500
        }

        response = requests.post(api_config['endpoint'], headers=headers, json=payload, timeout=30)

        if response.status_code == 200:
            result = response.json()
            text = result['choices'][0]['message']['content']
            return {"success": True, "text": text, "api": api_config['name']}
        else:
            return {"success": False, "error": f"Status {response.status_code}: {response.text}"}

    except Exception as e:
        return {"success": False, "error": str(e)}

def call_gemini_vision(image_path, api_config):
    """Google Gemini Vision API"""
    try:
        base64_image = encode_image_to_base64(image_path)

        url = f"{api_config['endpoint']}?key={api_config['api_key']}"

        payload = {
            "contents": [{
                "parts": [
                    {"text": "Extract all text from this image. If it's a multiple choice question, identify the question, options A, B, C, D, and the correct answer clearly."},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": base64_image
                        }
                    }
                ]
            }]
        }

        response = requests.post(url, json=payload, timeout=30)

        if response.status_code == 200:
            result = response.json()
            text = result['candidates'][0]['content']['parts'][0]['text']
            return {"success": True, "text": text, "api": api_config['name']}
        else:
            return {"success": False, "error": f"Status {response.status_code}: {response.text}"}

    except Exception as e:
        return {"success": False, "error": str(e)}

def call_claude_vision(image_path, api_config):
    """Anthropic Claude Vision API"""
    try:
        base64_image = encode_image_to_base64(image_path)

        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_config['api_key'],
            "anthropic-version": "2023-06-01"
        }

        payload = {
            "model": api_config['model'],
            "max_tokens": 1024,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/jpeg",
                                "data": base64_image
                            }
                        },
                        {
                            "type": "text",
                            "text": "Extract all text from this image. If it's a multiple choice question, identify the question, options A, B, C, D, and the correct answer."
                        }
                    ]
                }
            ]
        }

        response = requests.post(api_config['endpoint'], headers=headers, json=payload, timeout=30)

        if response.status_code == 200:
            result = response.json()
            text = result['content'][0]['text']
            return {"success": True, "text": text, "api": api_config['name']}
        else:
            return {"success": False, "error": f"Status {response.status_code}: {response.text}"}

    except Exception as e:
        return {"success": False, "error": str(e)}

def call_google_vision(image_path, api_config):
    """Google Cloud Vision OCR API"""
    try:
        base64_image = encode_image_to_base64(image_path)

        url = f"{api_config['endpoint']}?key={api_config['api_key']}"

        payload = {
            "requests": [{
                "image": {"content": base64_image},
                "features": [{"type": "TEXT_DETECTION"}]
            }]
        }

        response = requests.post(url, json=payload, timeout=30)

        if response.status_code == 200:
            result = response.json()
            if 'responses' in result and len(result['responses']) > 0:
                text = result['responses'][0].get('fullTextAnnotation', {}).get('text', '')
                return {"success": True, "text": text, "api": api_config['name']}
            else:
                return {"success": False, "error": "No text detected"}
        else:
            return {"success": False, "error": f"Status {response.status_code}"}

    except Exception as e:
        return {"success": False, "error": str(e)}

def call_azure_vision(image_path, api_config):
    """Azure Computer Vision OCR API"""
    try:
        with open(image_path, 'rb') as image_file:
            image_data = image_file.read()

        headers = {
            "Ocp-Apim-Subscription-Key": api_config['api_key'],
            "Content-Type": "application/octet-stream"
        }

        params = {"language": "en", "detectOrientation": "true"}

        response = requests.post(
            api_config['endpoint'],
            headers=headers,
            params=params,
            data=image_data,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            text = ""
            for region in result.get('regions', []):
                for line in region.get('lines', []):
                    for word in line.get('words', []):
                        text += word.get('text', '') + " "
                    text += "\n"
            return {"success": True, "text": text.strip(), "api": api_config['name']}
        else:
            return {"success": False, "error": f"Status {response.status_code}"}

    except Exception as e:
        return {"success": False, "error": str(e)}

def process_image_with_ai(image_path):
    """Try multiple AI APIs with automatic fallback"""
    print(f"🔍 Processing image with {len(AI_APIS)} AI APIs...")

    if not AI_APIS:
        return {
            "success": False,
            "text": "No AI APIs configured. Please add API keys to .env file",
            "api_used": "None",
            "correct_answer": "A"
        }

    for api_config in AI_APIS:
        print(f"⏳ Trying {api_config['name']}...")

        try:
            # Call appropriate API based on type
            if api_config['type'] == 'openai':
                result = call_openai_vision(image_path, api_config)
            elif api_config['type'] == 'gemini':
                result = call_gemini_vision(image_path, api_config)
            elif api_config['type'] == 'claude':
                result = call_claude_vision(image_path, api_config)
            elif api_config['type'] == 'google_vision':
                result = call_google_vision(image_path, api_config)
            elif api_config['type'] == 'azure':
                result = call_azure_vision(image_path, api_config)
            else:
                continue

            if result['success']:
                print(f"✅ Success with {api_config['name']}")
                api_usage_stats[api_config['name']]['success'] += 1
                api_usage_stats[api_config['name']]['last_used'] = datetime.datetime.now().isoformat()

                # Extract correct answer
                correct_ans = extract_correct_answer(result['text'])

                return {
                    "success": True,
                    "text": result['text'],
                    "api_used": api_config['name'],
                    "correct_answer": correct_ans
                }
            else:
                print(f"❌ Failed with {api_config['name']}: {result.get('error')}")
                api_usage_stats[api_config['name']]['failed'] += 1

        except Exception as e:
            print(f"💥 Exception with {api_config['name']}: {str(e)}")
            api_usage_stats[api_config['name']]['failed'] += 1
            continue

    # All APIs failed
    print("❌ All AI APIs failed")
    return {
        "success": False,
        "text": "All AI APIs failed to process the image",
        "api_used": "None",
        "correct_answer": "A"
    }

@app.route('/upload', methods=['POST'])
@app.route('/upload-image', methods=['POST'])
def upload_image():
    """Upload image and process with AI"""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image file"}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "Empty filename"}), 400

        # Save file
        filename = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + secure_filename(file.filename)
        save_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(save_path)

        print(f"📸 Image saved: {filename}")

        # Process with AI
        ai_result = process_image_with_ai(save_path)

        # Update global data
        global latest_image_data
        server_url = os.getenv("SERVER_URL", "http://localhost:5000")
        latest_image_data = {
            "image_url": f"{server_url}/uploads/{filename}",
            "ocr_text": ai_result['text'],
            "correct_answer": ai_result['correct_answer'],
            "api_used": ai_result['api_used'],
            "timestamp": datetime.datetime.now().isoformat()
        }

        return jsonify({
            "status": "success",
            "image_url": latest_image_data["image_url"],
            "ocr_text": latest_image_data["ocr_text"],
            "correct_answer": latest_image_data["correct_answer"],
            "api_used": latest_image_data["api_used"]
        })

    except Exception as e:
        print(f"💥 Upload error: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/get-latest-image', methods=['GET'])
def get_latest_image():
    """Get latest processed image data"""
    if not latest_image_data:
        return jsonify({"error": "No image yet"}), 404
    return jsonify(latest_image_data)

@app.route('/submit-answer', methods=['POST'])
def submit_answer():
    """Check submitted answer"""
    try:
        data = request.get_json()
        user_answer = data.get('answer', '').upper()
        correct = user_answer == latest_image_data.get('correct_answer', 'A')

        return jsonify({
            "is_correct": correct,
            "correct_answer": latest_image_data.get('correct_answer'),
            "feedback": "✅ Correct!" if correct else f"❌ Wrong! Correct answer is {latest_image_data.get('correct_answer')}"
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/trigger-capture', methods=['POST'])
def trigger_capture():
    """Trigger ESP32 to capture new image"""
    return jsonify({"status": "capture triggered"})

@app.route('/api-stats', methods=['GET'])
def api_stats():
    """Get API usage statistics"""
    return jsonify({
        "total_apis": len(AI_APIS),
        "enabled_apis": [api['name'] for api in AI_APIS],
        "usage_stats": api_usage_stats
    })

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "service": "ESP32-Flask-AI-Server",
        "apis_available": len(AI_APIS),
        "timestamp": datetime.datetime.now().isoformat()
    })

if __name__ == '__main__':
    port = int(os.getenv('PORT', 5000))
    print(f"🚀 Server starting on port {port}")
    print(f"📡 Available AI APIs: {len(AI_APIS)}")
    for api in AI_APIS:
        print(f"  ✓ {api['name']}")
    app.run(host='0.0.0.0', port=port, debug=True)