from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import cv2
import numpy as np
from PIL import Image
import io
import base64

from detector import PlaneDetector, decode_image_bytes, DEFAULT_CONF

app = Flask(__name__)
CORS(app)

detector = PlaneDetector()
print(f"Aerial model: {detector.aerial_path} (imgsz {detector.aerial_imgsz})")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    # Optional per-request confidence threshold (lets the UI add a slider later).
    try:
        conf = float(request.form.get('conf', DEFAULT_CONF))
        conf = min(max(conf, 0.0), 1.0)
    except (TypeError, ValueError):
        conf = DEFAULT_CONF

    try:
        image = decode_image_bytes(file.read())
        if image is None:
            return jsonify({'error': 'Could not decode image. Is it a valid image file?'}), 400

        detections, annotated = detector.detect(image, conf=conf)

        annotated = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        buffered = io.BytesIO()
        Image.fromarray(annotated).save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return jsonify({
            'image': f'data:image/png;base64,{img_str}',
            'detections': detections,
            'count': len(detections),
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("Starting Flask server on http://127.0.0.1:5000 ...")
    app.run(debug=True, port=5000, host='127.0.0.1')
