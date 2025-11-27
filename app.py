import cv2
import base64
import numpy as np
import os
from flask import Flask, render_template, request, jsonify
from camera_processor import CameraProcessor
from game_env import GameEnv
from dqn_agent import DQNAgent

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

cam_proc = CameraProcessor()
game_env = GameEnv()
agent = DQNAgent(state_size=6, action_size=6, load_model=True)
GAME_RUNNING = False

def encode_frame(frame):
    _, buffer = cv2.imencode('.jpg', frame)
    return base64.b64encode(buffer).decode('utf-8')

@app.route('/')
def index(): return render_template('index.html')

@app.route('/start_camera', methods=['POST'])
def start_camera():
    if cam_proc.initialize_camera(): return jsonify({'status': 'ok'})
    return jsonify({'error': 'fail'}), 500

@app.route('/set_warzone', methods=['POST'])
def set_warzone():
    cam_proc.target_mode = 'warzone'
    return jsonify({'status': 'ok'})

@app.route('/upload_target_face', methods=['POST'])
def upload_face():
    if 'face_image' not in request.files: return jsonify({'error': 'no file'}), 400
    file = request.files['face_image']
    path = os.path.join(app.config['UPLOAD_FOLDER'], 'target_face.jpg')
    file.save(path)
    if cam_proc.set_target_image(path): return jsonify({'status': 'ok'})
    return jsonify({'error': 'fail'}), 400

@app.route('/start_game', methods=['POST'])
def start_game():
    global GAME_RUNNING
    # No user mode check needed anymore
    if not cam_proc.target_mode: cam_proc.target_mode = 'warzone'
    
    game_env.reset()
    GAME_RUNNING = True
    return jsonify({'status': 'started'})

@app.route('/stop_game', methods=['POST'])
def stop_game():
    global GAME_RUNNING
    GAME_RUNNING = False
    agent.save('trained_model.pth')
    cam_proc.reset_tracking()
    return jsonify({'status': 'stopped'})

@app.route('/get_camera_frame')
def get_preview():
    frame, _ = cam_proc.get_preview_frame()
    if frame is None: return jsonify({'error': 'no sig'})
    return jsonify({'frame': encode_frame(frame)})

@app.route('/get_frame')
def get_game_frame():
    global GAME_RUNNING
    if not GAME_RUNNING: return jsonify({'error': 'stopped'})
    
    ret, frame = cam_proc.cap.read()
    if not ret: return jsonify({'error': 'cam fail'})
    
    # 1. Detect
    detections, processed_frame = cam_proc.detect_targets(frame)
    game_env.update_targets(detections)
    
    # 2. Agent Action (Always Active)
    state = game_env.get_state()
    dist_to_head = np.sqrt(state[4]**2 + state[5]**2)
    
    # Force shoot if very close and hostile (reflex)
    if state[3] == 1.0 and dist_to_head < 0.05:
        action = 4
    else:
        action = agent.act(state)
        
    next_s, reward, done, _ = game_env.step(action)
    agent.remember(state, action, reward, next_s, done)
    if len(agent.memory) > 32: agent.replay(32)
    
    # 3. Draw
    final = cam_proc.draw_game_overlay(
        processed_frame, detections, game_env.score, game_env.ammo, game_env.aim_pos, game_env.cooldown
    )
    
    if game_env.ammo <= 0:
        GAME_RUNNING = False
        cam_proc.reset_tracking()

    return jsonify({
        'frame': encode_frame(final),
        'score': game_env.score,
        'ammo': game_env.ammo,
        'cooldown': game_env.cooldown,
        'epsilon': f"{agent.epsilon:.2f}"
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)