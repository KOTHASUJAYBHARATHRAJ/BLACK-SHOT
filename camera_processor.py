import cv2
import numpy as np

class CameraProcessor:
    def __init__(self):
        # Load Detectors
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.profile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_profileface.xml')
        self.body_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')
        
        self.cap = None
        self.target_mode = None 
        self.target_hist = None 

    def initialize_camera(self):
        if self.cap is not None and self.cap.isOpened(): return True
        self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not self.cap.isOpened(): 
            self.cap = cv2.VideoCapture(1, cv2.CAP_DSHOW)
        
        if self.cap.isOpened():
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            return True
        return False

    def reset_tracking(self):
        self.target_mode = None
        self.target_hist = None

    def set_target_image(self, image_path):
        img = cv2.imread(image_path)
        if img is None: return False
        self.target_mode = 'face'
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_roi = hsv[y+int(h*0.2):y+int(h*0.8), x+int(w*0.2):x+int(w*0.8)]
        else:
            h, w = hsv.shape[:2]
            face_roi = hsv[int(h*0.3):int(h*0.7), int(w*0.3):int(w*0.7)]

        self.target_hist = cv2.calcHist([face_roi], [0, 1], None, [180, 256], [0, 180, 0, 256])
        cv2.normalize(self.target_hist, self.target_hist, 0, 255, cv2.NORM_MINMAX)
        return True

    def get_preview_frame(self):
        if not self.cap or not self.cap.isOpened(): return None, []
        ret, frame = self.cap.read()
        if not ret: return None, []
        frame = cv2.flip(frame, 1)
        return frame, []
    
    def detect_targets(self, frame):
        frame = cv2.flip(frame, 1)
        
        detections = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        rects = self.face_cascade.detectMultiScale(gray, 1.3, 5)
        det_type = 'face'
        
        if len(rects) == 0:
            rects = self.profile_cascade.detectMultiScale(gray, 1.3, 5)
            det_type = 'face'
            
        if len(rects) == 0:
            rects = self.body_cascade.detectMultiScale(gray, 1.1, 3)
            det_type = 'body'
            
        for (x, y, w, h) in rects:
            is_hostile = False
            score = 0.0
            
            if self.target_mode == 'warzone':
                is_hostile = True
                score = 1.0 
            elif self.target_mode == 'face' and self.target_hist is not None:
                roi = hsv_frame[y:y+h, x:x+w]
                if roi.size > 0:
                    roi_hist = cv2.calcHist([roi], [0, 1], None, [180, 256], [0, 180, 0, 256])
                    cv2.normalize(roi_hist, roi_hist, 0, 255, cv2.NORM_MINMAX)
                    score = cv2.compareHist(self.target_hist, roi_hist, cv2.HISTCMP_CORREL)
                    if score > 0.25: is_hostile = True

            if det_type == 'body':
                hx1 = x + int(w * 0.3); hx2 = x + int(w * 0.7)
                hy1 = y; hy2 = y + int(h * 0.3)
            else:
                hx1 = x; hx2 = x + w
                hy1 = y; hy2 = y + int(h * 0.5)

            detections.append({
                'box': (x, y, w, h),
                'head_zone': (hx1, hy1, hx2, hy2),
                'type': 'HOSTILE' if is_hostile else 'CIVILIAN',
                'score': score
            })
            
        return detections, frame

    def draw_game_overlay(self, frame, detections, score, ammo, aim_pos, cooldown):
        h_img, w_img = frame.shape[:2]
        
        # Draw Targets
        for t in detections:
            x, y, w, h = t['box']
            hx1, hy1, hx2, hy2 = t['head_zone']
            
            if t['type'] == 'HOSTILE':
                color = (0, 0, 255) # RED
                cv2.rectangle(frame, (hx1, hy1), (hx2, hy2), (0, 255, 255), 2)
            else:
                color = (0, 255, 0) # GREEN
                
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 1)

        # Draw Aim Crosshair (AI Controlled)
        aim_x = int(aim_pos[0] * w_img)
        aim_y = int(aim_pos[1] * h_img)
        
        # Red if ready to shoot, Gray if cooling down
        c = (0, 0, 255) if cooldown == 0 else (100, 100, 100)
        
        cv2.circle(frame, (aim_x, aim_y), 5, c, -1)
        cv2.line(frame, (aim_x-40, aim_y), (aim_x+40, aim_y), c, 2)
        cv2.line(frame, (aim_x, aim_y-40), (aim_x, aim_y+40), c, 2)
        
        return frame