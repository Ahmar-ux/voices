import os
import uuid
import io
from flask import Flask, request, jsonify, send_file, after_this_request
from flask_cors import CORS
import numpy as np
import soundfile as sf
import noisereduce as nr
import librosa

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def save_audio_file(audio_data, sample_rate):
    filename = f"{uuid.uuid4()}.wav"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    sf.write(filepath, audio_data, sample_rate)
    return filename

def load_audio_file(filepath):
    audio, sr = librosa.load(filepath, sr=None)
    return audio, sr

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    filename = f"{uuid.uuid4()}_{file.filename}"
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    file.save(filepath)
    
    duration = librosa.get_duration(path=filepath)
    
    return jsonify({
        'filename': filename,
        'duration': duration,
        'message': 'File uploaded successfully'
    })

@app.route('/record', methods=['POST'])
def save_recording():
    data = request.json
    if 'audio' not in data:
        return jsonify({'error': 'No audio data provided'}), 400
    
    audio_data = np.array(data['audio'], dtype=np.float32)
    sample_rate = data.get('sampleRate', 44100)
    
    filename = save_audio_file(audio_data, sample_rate)
    
    return jsonify({
        'filename': filename,
        'message': 'Recording saved successfully'
    })

@app.route('/noise-reduce', methods=['POST'])
def noise_reduce():
    data = request.json
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        stationary = data.get('stationary', True)
        noise_amount = data.get('noiseAmount', 0.8)
        
        reduced_audio = nr.reduce_noise(
            y=audio,
            sr=sr,
            stationary=stationary,
            n_fft=2048,
            prop_decrease=noise_amount
        )
        
        output_filename = save_audio_file(reduced_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Noise reduction applied successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/trim', methods=['POST'])
def trim_audio():
    data = request.json
    filename = data.get('filename')
    start_time = data.get('startTime', 0)
    end_time = data.get('endTime')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        start_sample = int(start_time * sr)
        if end_time:
            end_sample = int(end_time * sr)
            trimmed_audio = audio[start_sample:end_sample]
        else:
            trimmed_audio = audio[start_sample:]
        
        output_filename = save_audio_file(trimmed_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Audio trimmed successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/volume', methods=['POST'])
def adjust_volume():
    data = request.json
    filename = data.get('filename')
    factor = data.get('factor', 1.0)
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        adjusted_audio = audio * factor
        adjusted_audio = np.clip(adjusted_audio, -1.0, 1.0)
        
        output_filename = save_audio_file(adjusted_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Volume adjusted successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/speed', methods=['POST'])
def adjust_speed():
    data = request.json
    filename = data.get('filename')
    factor = data.get('factor', 1.0)
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        adjusted_audio = librosa.effects.time_stretch(audio, rate=factor)
        
        output_filename = save_audio_file(adjusted_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Speed adjusted successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/pitch', methods=['POST'])
def adjust_pitch():
    data = request.json
    filename = data.get('filename')
    semitones = data.get('semitones', 0)
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        adjusted_audio = librosa.effects.pitch_shift(audio, sr=sr, n_steps=semitones)
        
        output_filename = save_audio_file(adjusted_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Pitch adjusted successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/normalize', methods=['POST'])
def normalize_audio():
    data = request.json
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        normalized_audio = audio / np.max(np.abs(audio)) if np.max(np.abs(audio)) > 0 else audio
        
        output_filename = save_audio_file(normalized_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Audio normalized successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/compress', methods=['POST'])
def compress_audio():
    data = request.json
    filename = data.get('filename')
    threshold = data.get('threshold', 2.0)
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        compressed_audio = np.sign(audio) * np.minimum(np.abs(audio) * threshold, 1.0)
        
        output_filename = save_audio_file(compressed_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Audio compressed successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/fade', methods=['POST'])
def fade_audio():
    data = request.json
    filename = data.get('filename')
    fade_type = data.get('type', 'in')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        length = len(audio)
        
        if fade_type == 'in':
            fade_curve = np.linspace(0, 1, int(length * 0.1))
            fade_curve = np.concatenate([fade_curve, np.ones(length - len(fade_curve))])
        else:
            fade_curve = np.linspace(1, 0, int(length * 0.1))
            fade_curve = np.concatenate([np.ones(length - len(fade_curve)), fade_curve])
        
        faded_audio = audio * fade_curve
        
        output_filename = save_audio_file(faded_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': f'Fade {fade_type} applied successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/reverse', methods=['POST'])
def reverse_audio():
    data = request.json
    filename = data.get('filename')
    
    if not filename:
        return jsonify({'error': 'No filename provided'}), 400
    
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        audio, sr = load_audio_file(filepath)
        
        reversed_audio = audio[::-1]
        
        output_filename = save_audio_file(reversed_audio, sr)
        
        return jsonify({
            'filename': output_filename,
            'message': 'Audio reversed successfully'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<filename>', methods=['GET'])
def download_file(filename):
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    return send_file(filepath, as_attachment=True, download_name=filename)

@app.route('/get-audio/<filename>', methods=['GET'])
def get_audio(filename):
    filepath = os.path.join(UPLOAD_FOLDER, filename)
    if not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    audio, sr = load_audio_file(filepath)
    audio_list = audio.tolist()
    
    return jsonify({
        'audio': audio_list,
        'sampleRate': sr,
        'duration': len(audio) / sr
    })

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'ok', 'message': 'Voice Editor API is running'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
