"""
手写数字识别Web应用
使用模块化的my_mnist包
"""

from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import base64

# 导入模块化的识别器
from my_mnist import DigitRecognizer

app = Flask(__name__)

# 初始化识别器（全局单例）
try:
    recognizer = DigitRecognizer()
    print("Recognizer initialized successfully")
except Exception as e:
    print("Recognizer initialization failed:", str(e))
    recognizer = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not recognizer:
        return jsonify({'error': 'Recognizer not initialized'}), 500
    
    try:
        # 获取前端发送的图像数据
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        
        # 解码base64图像
        image_bytes = base64.b64decode(image_data)
        image = Image.open(io.BytesIO(image_bytes)).convert('L')
        
        # 使用模块化识别器进行预测
        result = recognizer.predict_canvas(image)
        
        # 格式化结果
        response = {
            'prediction': result['prediction'],
            'confidence': float(result['confidence']),
            'probabilities': {str(item['digit']): float(item['probability']) 
                            for item in result['probabilities']}
        }
        
        return jsonify(response)
    
    except Exception as e:
        print("Prediction error:", str(e))
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
