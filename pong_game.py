import pygame
import numpy as np
import random

# Initialisation Pygame
pygame.init()

# Constantes
WINDOW_WIDTH = 800
WINDOW_HEIGHT = 600
PADDLE_WIDTH = 20
PADDLE_HEIGHT = 100
BALL_SIZE = 15
PADDLE_SPEED = 5
BALL_SPEED = 4

# Couleurs
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 0, 0)

class PongGame:
    def __init__(self):
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("Pong AI Training")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 36)
        self.reset_game()
        
    def reset_game(self):
        # Position des raquettes
        self.left_paddle_y = WINDOW_HEIGHT // 2 - PADDLE_HEIGHT // 2
        self.right_paddle_y = WINDOW_HEIGHT // 2 - PADDLE_HEIGHT // 2
        
        # Position et vitesse de la balle
        self.ball_x = WINDOW_WIDTH // 2
        self.ball_y = WINDOW_HEIGHT // 2
        self.ball_vel_x = random.choice([-BALL_SPEED, BALL_SPEED])
        self.ball_vel_y = random.choice([-BALL_SPEED, BALL_SPEED])
        
        # Scores
        self.left_score = 0
        self.right_score = 0
        
    def get_state(self):
        """État du jeu pour l'IA : position normalisée"""
        return np.array([
            self.ball_x / WINDOW_WIDTH,                    # Position X balle (0-1)
            self.ball_y / WINDOW_HEIGHT,                   # Position Y balle (0-1)
            self.ball_vel_x / BALL_SPEED,                  # Vitesse X balle (-1 ou 1)
            self.ball_vel_y / BALL_SPEED,                  # Vitesse Y balle (-1 ou 1)
            self.left_paddle_y / (WINDOW_HEIGHT - PADDLE_HEIGHT),  # Position raquette gauche
            self.right_paddle_y / (WINDOW_HEIGHT - PADDLE_HEIGHT)  # Position raquette droite
        ], dtype=np.float32)
        
    def step(self, left_action, right_action):
        """Faire un pas dans le jeu"""
        # Mouvement des raquettes
        if left_action == 1 and self.left_paddle_y > 0:  # Haut
            self.left_paddle_y -= PADDLE_SPEED
        elif left_action == 2 and self.left_paddle_y < WINDOW_HEIGHT - PADDLE_HEIGHT:  # Bas
            self.left_paddle_y += PADDLE_SPEED
            
        if right_action == 1 and self.right_paddle_y > 0:  # Haut
            self.right_paddle_y -= PADDLE_SPEED
        elif right_action == 2 and self.right_paddle_y < WINDOW_HEIGHT - PADDLE_HEIGHT:  # Bas
            self.right_paddle_y += PADDLE_SPEED
            
        # Mouvement de la balle
        self.ball_x += self.ball_vel_x
        self.ball_y += self.ball_vel_y
        
        # Rebonds haut/bas
        if self.ball_y <= BALL_SIZE or self.ball_y >= WINDOW_HEIGHT - BALL_SIZE:
            self.ball_vel_y = -self.ball_vel_y
            
        # Collision avec raquettes
        reward_left = 0
        reward_right = 0
        game_over = False
        
        # Raquette gauche
        if (self.ball_x <= PADDLE_WIDTH + BALL_SIZE and 
            self.left_paddle_y <= self.ball_y <= self.left_paddle_y + PADDLE_HEIGHT):
            self.ball_vel_x = abs(self.ball_vel_x)  # Rebond vers la droite
            reward_left = 1  # Récompense pour toucher la balle
            
        # Raquette droite
        if (self.ball_x >= WINDOW_WIDTH - PADDLE_WIDTH - BALL_SIZE and 
            self.right_paddle_y <= self.ball_y <= self.right_paddle_y + PADDLE_HEIGHT):
            self.ball_vel_x = -abs(self.ball_vel_x)  # Rebond vers la gauche
            reward_right = 1  # Récompense pour toucher la balle
            
        # Points marqués
        if self.ball_x < 0:  # Point pour la droite
            self.right_score += 1
            reward_right = 10
            reward_left = -10
            game_over = True
            
        elif self.ball_x > WINDOW_WIDTH:  # Point pour la gauche
            self.left_score += 1
            reward_left = 10
            reward_right = -10
            game_over = True
            
        return self.get_state(), reward_left, reward_right, game_over
        
    def render(self):
        """Afficher le jeu"""
        self.screen.fill(BLACK)
        
        # Raquettes
        pygame.draw.rect(self.screen, WHITE, (10, self.left_paddle_y, PADDLE_WIDTH, PADDLE_HEIGHT))
        pygame.draw.rect(self.screen, WHITE, (WINDOW_WIDTH - 30, self.right_paddle_y, PADDLE_WIDTH, PADDLE_HEIGHT))
        
        # Balle
        pygame.draw.circle(self.screen, RED, (int(self.ball_x), int(self.ball_y)), BALL_SIZE)
        
        # Ligne centrale
        for i in range(0, WINDOW_HEIGHT, 20):
            pygame.draw.rect(self.screen, WHITE, (WINDOW_WIDTH//2 - 2, i, 4, 10))
            
        # Scores
        left_text = self.font.render(str(self.left_score), True, WHITE)
        right_text = self.font.render(str(self.right_score), True, WHITE)
        self.screen.blit(left_text, (WINDOW_WIDTH//4, 50))
        self.screen.blit(right_text, (3*WINDOW_WIDTH//4, 50))
        
        pygame.display.flip()
        self.clock.tick(60)
