import numpy as np
import random

class GameEnv:
    def __init__(self):
        self.width = 640
        self.height = 480
        self.reset()
        
    def reset(self):
        # FIX: Start at RANDOM position, not center
        # This prevents the agent from getting stuck in one loop
        self.aim_pos = [random.uniform(0.2, 0.8), random.uniform(0.2, 0.8)]
        
        self.cooldown = 0
        self.ammo = 50
        self.score = 0
        self.targets = []
        self.prev_dist = 1.0 
        return self.get_state()
    
    def update_targets(self, detections):
        self.targets = detections
        
    def get_state(self):
        # [AimX, AimY, Cooldown, HasHostile, DeltaX, DeltaY]
        delta_x, delta_y = 0.0, 0.0
        has_hostile = 0.0
        min_dist = 10.0
        
        if self.targets:
            for t in self.targets:
                if t['type'] == 'HOSTILE':
                    has_hostile = 1.0
                    hx1, hy1, hx2, hy2 = t['head_zone']
                    head_cx = (hx1 + hx2) / 2 / self.width
                    head_cy = (hy1 + hy2) / 2 / self.height
                    
                    dist = np.sqrt((self.aim_pos[0]-head_cx)**2 + (self.aim_pos[1]-head_cy)**2)
                    
                    if dist < min_dist:
                        min_dist = dist
                        # Vector TO the target
                        delta_x = head_cx - self.aim_pos[0]
                        delta_y = head_cy - self.aim_pos[1]
        
        self.current_dist = min_dist
        return np.array([
            self.aim_pos[0],
            self.aim_pos[1],
            self.cooldown / 5.0,
            has_hostile,
            delta_x, 
            delta_y
        ])
    
    def step(self, action):
        reward = 0
        done = False
        if self.cooldown > 0: self.cooldown -= 1
        
        # 0-3: Move
        speed = 0.04
        if action == 0: self.aim_pos[0] -= speed # Left
        elif action == 1: self.aim_pos[0] += speed # Right
        elif action == 2: self.aim_pos[1] -= speed # Up
        elif action == 3: self.aim_pos[1] += speed # Down
        
        # WALL PENALTY (Prevents sticking to left/right)
        # If hits wall (0.0 or 1.0), punish heavily and clamp
        hit_wall = False
        if self.aim_pos[0] <= 0:
            self.aim_pos[0] = 0
            hit_wall = True
        elif self.aim_pos[0] >= 1:
            self.aim_pos[0] = 1
            hit_wall = True
            
        if self.aim_pos[1] <= 0: self.aim_pos[1] = 0; hit_wall = True
        elif self.aim_pos[1] >= 1: self.aim_pos[1] = 1; hit_wall = True
        
        if hit_wall:
            reward -= 5 # Don't hug the wall!

        # Tracking Reward
        if self.targets and self.current_dist < self.prev_dist:
            reward += 0.5 
        self.prev_dist = self.current_dist

        # 4: Shoot
        if action == 4:
            if self.cooldown == 0 and self.ammo > 0:
                self.ammo -= 1
                self.cooldown = 8
                
                result = self._check_hit()
                if result == 'HEADSHOT':
                    reward += 20; self.score += 1
                elif result == 'BODY':
                    reward -= 2
                elif result == 'CIVILIAN':
                    reward -= 20; self.score -= 1
                else:
                    reward -= 5
            else:
                reward -= 1
        
        if self.ammo <= 0: done = True
        return self.get_state(), reward, done, {}
    
    def _check_hit(self):
        ax = self.aim_pos[0] * self.width
        ay = self.aim_pos[1] * self.height
        
        for t in self.targets:
            bx, by, bw, bh = t['box']
            hx1, hy1, hx2, hy2 = t['head_zone']
            
            pad = 30 # Generous padding
            
            if (hx1-pad < ax < hx2+pad) and (hy1-pad < ay < hy2+pad):
                if t['type'] == 'HOSTILE': return 'HEADSHOT'
                else: return 'CIVILIAN'
                
            if (bx < ax < bx+bw) and (by < ay < by+bh):
                if t['type'] == 'HOSTILE': return 'BODY'
                else: return 'CIVILIAN'
        return 'MISS'