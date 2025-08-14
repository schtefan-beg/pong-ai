import pygame
import numpy as np
import matplotlib.pyplot as plt
from pong_game import PongGame
from neural_network import DQNAgent
import time

def train_agents():
    # Initialiser le jeu et les agents
    game = PongGame()
    left_agent = DQNAgent()
    right_agent = DQNAgent()
    
    # Variables d'entraînement
    episodes = 1000
    scores_left = []
    scores_right = []
    episodes_list = []
    
    print("🎮 Début de l'entraînement des agents Pong AI")
    device = next(left_agent.q_network.parameters()).device
    print(f"📱 Device utilisé: {device}")
    
    for episode in range(episodes):
        game.reset_game()
        state = game.get_state()
        total_reward_left = 0
        total_reward_right = 0
        steps = 0
        max_steps = 1000  # Éviter les parties infinies
        
        while steps < max_steps:
            # Actions des agents
            left_action = left_agent.act(state)
            right_action = right_agent.act(state)
            
            # Faire un pas dans le jeu
            next_state, reward_left, reward_right, game_over = game.step(left_action, right_action)
            
            # Stocker les expériences
            left_agent.remember(state, left_action, reward_left, next_state, game_over)
            right_agent.remember(state, right_action, reward_right, next_state, game_over)
            
            # Mise à jour des récompenses totales
            total_reward_left += reward_left
            total_reward_right += reward_right
            
            state = next_state
            steps += 1
            
            # Affichage pendant l'entraînement (tous les 50 épisodes)
            if episode % 50 == 0:
                game.render()
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit()
                        return
            
            if game_over:
                break
                
        # Entraîner les réseaux
        left_agent.replay(32)
        right_agent.replay(32)
        
        # Mise à jour des réseaux cibles (tous les 10 épisodes)
        if episode % 10 == 0:
            left_agent.update_target_network()
            right_agent.update_target_network()
            
        # Enregistrer les scores
        scores_left.append(game.left_score)
        scores_right.append(game.right_score)
        episodes_list.append(episode)
        
        # Affichage des progrès
        if episode % 100 == 0:
            avg_left = np.mean(scores_left[-100:])
            avg_right = np.mean(scores_right[-100:])
            print(f"Épisode {episode}")
            print(f"  Score moyen Gauche: {avg_left:.2f}")
            print(f"  Score moyen Droite: {avg_right:.2f}")
            print(f"  Epsilon: {left_agent.epsilon:.3f}")
            print(f"  Steps par partie: {steps}")
            print("-" * 40)
    
    # Sauvegarder les modèles
    torch.save(left_agent.q_network.state_dict(), 'pong_left_agent.pth')
    torch.save(right_agent.q_network.state_dict(), 'pong_right_agent.pth')
    
    # Graphiques des résultats
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(episodes_list, scores_left, label='Agent Gauche', alpha=0.7)
    plt.plot(episodes_list, scores_right, label='Agent Droite', alpha=0.7)
    plt.xlabel('Épisodes')
    plt.ylabel('Score par Partie')
    plt.title('Évolution des Scores')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    # Moyennes mobiles sur 50 épisodes
    window = 50
    avg_left = [np.mean(scores_left[i:i+window]) for i in range(len(scores_left)-window+1)]
    avg_right = [np.mean(scores_right[i:i+window]) for i in range(len(scores_right)-window+1)]
    
    plt.plot(avg_left, label='Moyenne Agent Gauche')
    plt.plot(avg_right, label='Moyenne Agent Droite')
    plt.xlabel(f'Épisodes (fenêtre {window})')
    plt.ylabel('Score Moyen')
    plt.title('Moyennes Mobiles des Scores')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('pong_training_results.png')
    plt.show()
    
    print("✅ Entraînement terminé!")
    print("📁 Modèles sauvegardés: pong_left_agent.pth, pong_right_agent.pth")
    print("📊 Graphiques sauvegardés: pong_training_results.png")

if __name__ == "__main__":
    train_agents()
