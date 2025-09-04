import numpy as np
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score

# Exemplo de dados binários para reconhecimento de letras (A, B)
# Cada linha representa um vetor de características simplificado
X = np.array([
    [1, 0, 1, 0],  # Letra A
    [1, 1, 1, 0],  # Letra A
    [0, 1, 0, 1],  # Letra B
    [0, 1, 1, 1],  # Letra B
])
y = np.array(['A', 'A', 'B', 'B'])

# Treinamento do perceptron
clf = Perceptron(max_iter=1000, tol=1e-3)
clf.fit(X, y)

# Predição
y_pred = clf.predict(X)
acc = accuracy_score(y, y_pred)
print(f'Acurácia: {acc*100:.2f}%')
print('Predições:', y_pred)
