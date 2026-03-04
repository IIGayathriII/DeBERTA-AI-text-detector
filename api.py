"""
Flask API for AI-generated text detection.
Serves the fine-tuned DeBERTa model via REST API.
"""

from flask import Flask, request, jsonify
from inference import AITextDetector
import logging
from datetime import datetime
import json

app = Flask(__name__)
app.config['JSON_SORT_KEYS'] = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize detector
try:
    detector = AITextDetector(model_dir="./models/deberta_ai_detector")
    logger.info("Model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load model: {e}")
    detector = None

# Request counter
request_count = 0

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        "status": "healthy",
        "model_loaded": detector is not None,
        "timestamp": datetime.now().isoformat()
    }), 200

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict if text is AI-generated or human-written.
    
    Request body:
    {
        "text": "Your text here",
        "return_probabilities": true  // optional
    }
    
    Response:
    {
        "prediction": "human",
        "is_ai_generated": false,
        "confidence": 0.95,
        "probabilities": {...}
    }
    """
    global request_count
    request_count += 1
    
    if not detector:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Missing 'text' field in request"}), 400
        
        text = data.get('text', '').strip()
        return_probabilities = data.get('return_probabilities', True)
        
        if not text:
            return jsonify({"error": "Text cannot be empty"}), 400
        
        if len(text) > 10000:
            return jsonify({"error": "Text too long (max 10000 characters)"}), 400
        
        # Make prediction
        result = detector.predict(text, return_probabilities=return_probabilities)
        
        return jsonify(result), 200
    
    except Exception as e:
        logger.error(f"Error in /predict: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/analyze', methods=['POST'])
def analyze():
    """
    Detailed analysis of a text.
    
    Request body:
    {
        "text": "Your text here"
    }
    
    Response includes text statistics and prediction.
    """
    if not detector:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Missing 'text' field"}), 400
        
        text = data.get('text', '').strip()
        
        if not text:
            return jsonify({"error": "Text cannot be empty"}), 400
        
        analysis = detector.analyze_text(text)
        
        return jsonify(analysis), 200
    
    except Exception as e:
        logger.error(f"Error in /analyze: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/batch', methods=['POST'])
def batch_predict():
    """
    Batch predictions for multiple texts.
    
    Request body:
    {
        "texts": ["text1", "text2", "text3"]
    }
    
    Response: List of predictions
    """
    if not detector:
        return jsonify({"error": "Model not loaded"}), 500
    
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({"error": "Missing 'texts' field"}), 400
        
        texts = data.get('texts', [])
        
        if not isinstance(texts, list):
            return jsonify({"error": "'texts' must be a list"}), 400
        
        if len(texts) > 100:
            return jsonify({"error": "Maximum 100 texts per request"}), 400
        
        if not texts:
            return jsonify({"error": "Empty texts list"}), 400
        
        results = detector.predict_batch(texts, return_probabilities=True)
        
        return jsonify({
            "count": len(results),
            "results": results
        }), 200
    
    except Exception as e:
        logger.error(f"Error in /batch: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/stats', methods=['GET'])
def stats():
    """Get API statistics."""
    return jsonify({
        "requests_processed": request_count,
        "timestamp": datetime.now().isoformat()
    }), 200

@app.route('/', methods=['GET'])
def index():
    """API documentation."""
    docs = {
        "name": "AI-Generated Text Detector API",
        "version": "1.0.0",
        "description": "REST API for detecting AI-generated text using fine-tuned DeBERTa",
        "endpoints": {
            "GET /health": {
                "description": "Health check",
                "example": "curl http://localhost:5000/health"
            },
            "POST /predict": {
                "description": "Single text prediction",
                "body": {"text": "Your text"},
                "example": 'curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d \'{"text": "Hello world"}\''
            },
            "POST /analyze": {
                "description": "Detailed text analysis with statistics",
                "body": {"text": "Your text"},
                "example": 'curl -X POST http://localhost:5000/analyze -H "Content-Type: application/json" -d \'{"text": "Hello world"}\''
            },
            "POST /batch": {
                "description": "Batch predictions for multiple texts",
                "body": {"texts": ["text1", "text2"]},
                "example": 'curl -X POST http://localhost:5000/batch -H "Content-Type: application/json" -d \'{"texts": ["Hello", "World"]}\''
            },
            "GET /stats": {
                "description": "API statistics",
                "example": "curl http://localhost:5000/stats"
            }
        },
        "usage": {
            "python": {
                "single": 'curl -X POST http://localhost:5000/predict -H "Content-Type: application/json" -d \'{"text": "Your text here"}\'',
                "batch": 'curl -X POST http://localhost:5000/batch -H "Content-Type: application/json" -d \'{"texts": ["text1", "text2"]}\''
            }
        }
    }
    return jsonify(docs), 200

@app.errorhandler(400)
def bad_request(error):
    return jsonify({"error": "Bad request"}), 400

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Run AI Text Detector API')
    parser.add_argument('--host', type=str, default='127.0.0.1', help='Host to run on')
    parser.add_argument('--port', type=int, default=5000, help='Port to run on')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode')
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print("AI-Generated Text Detector API")
    print(f"{'='*60}")
    print(f"Starting server on http://{args.host}:{args.port}")
    print(f"Visit http://{args.host}:{args.port}/ for documentation")
    print(f"{'='*60}\n")
    
    app.run(host=args.host, port=args.port, debug=args.debug)
