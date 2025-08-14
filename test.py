import pygame
import torch
from pong_game import PongGame
from neural_network import DQNAgent, device

def test_trained_agents():
    """Tester les agents entraînés"""
    # Charger le jeu et les agents
    game = PongGame()
    left_agent = DQNAgent()
    right_agent = DQNAgent()
    
    # Charger les modèles entraînés
    try:
        left_agent.q_network.load_state_dict(torch.load('pong_left_agent.pth'))
        right_agent.q_network.load_state_dict(torch.load('pong_right_agent.pth'))
        print("✅ Modèles chargés avec succès!")
    except FileNotFoundError:
        print("❌ Modèles non trouvés. Lancez d'abord train.py")
        return
    
    # Mode évaluation (pas d'exploration)
    left_agent.epsilon = 0
    right_agent.epsilon = 0
    
    print("🎮 Test des agents entraînés - Appuyez sur ESC pour quitter")
    
    running = True
    game.reset_game()
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:  # Reset
                    game.reset_game()
        
        # Obtenir l'état actuel
        state = game.get_state()
        
        # Actions des agents
        left_action = left_agent.act(state)
        right_action = right_agent.act(state)
        
        # Faire un pas
        _, _, _, game_over = game.step(left_action, right_action)
        
        # Afficher
        game.render()
        
        # Redémarrer si partie finie
        if game_over:
            pygame.time.wait(1000)  # Pause de 1 seconde
            game.reset_game()
    
    pygame.quit()

if __name__ == "__main__":
    test_trained_agents()
