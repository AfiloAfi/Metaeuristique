import networkx as nx
import matplotlib.pyplot as plt

# Données
DIST_8 = [
    [0, 120, 230, 340, 210, 400, 320, 290],
    [120, 0, 150, 280, 300, 420, 310, 260],
    [230, 150, 0, 190, 220, 350, 270, 310],
    [340, 280, 190, 0, 160, 200, 180, 150],
    [210, 300, 220, 160, 0, 170, 140, 200],
    [400, 420, 350, 200, 170, 0, 130, 180],
    [320, 310, 270, 180, 140, 130, 0, 120],
    [290, 260, 310, 150, 200, 180, 120, 0]
]
villes_8 = ["Casa", "Tanger", "Rabat", "Larache", "Merr", "Fès", "Meknès", "Agadir"]

# Création du graphe complet
G = nx.Graph()

# Ajouter les noeuds
for ville in villes_8:
    G.add_node(ville)

# Ajouter les arêtes avec poids
N = len(villes_8)
for i in range(N):
    for j in range(i+1, N):
        dist = DIST_8[i][j]
        G.add_edge(villes_8[i], villes_8[j], weight=dist)

# Positionnement des noeuds avec l'algorithme spring layout
pos = nx.spring_layout(G, seed=42)  # seed pour la reproductibilité

# Dessiner les noeuds
nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=700)

# Dessiner les arêtes
nx.draw_networkx_edges(G, pos, width=1, alpha=0.7)

# Dessiner les labels des noeuds
nx.draw_networkx_labels(G, pos, font_size=10, font_family="sans-serif")

# Dessiner les poids sur les arêtes
edge_labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

# Afficher
plt.title("Graphe TSP - Distances entre villes")
plt.axis('off')
plt.show()
