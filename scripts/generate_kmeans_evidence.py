"""Generate PCA visualization and elbow evidence for the non-supervised comparison."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.paths import FIGURES_DIR, PROCESSED_TRAIN_X_ORIGINAL_PATH, RESULTS_DIR
from src.modeling import RANDOM_STATE

import pandas as pd


def main() -> None:
    X_train = pd.read_csv(PROCESSED_TRAIN_X_ORIGINAL_PATH)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    components = pca.fit_transform(X_train)

    inertias = []
    cluster_range = range(1, 11)
    labels_by_k = {}
    for k in cluster_range:
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        model.fit(components)
        inertias.append(model.inertia_)
        if k == 4:
            labels_by_k[k] = model.labels_

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(list(cluster_range), inertias, marker='o')
    ax.axvline(4, color='#d64f63', linestyle='--', label='4 clusters seleccionado')
    ax.set_xlabel('Número de clusters')
    ax.set_ylabel('Inercia')
    ax.set_title('Método del codo para K-Means')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    elbow_path = FIGURES_DIR / '22_kmeans_metodo_del_codo.png'
    fig.savefig(elbow_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(
        components[:, 0],
        components[:, 1],
        c=labels_by_k[4],
        cmap='tab10',
        s=18,
        alpha=0.82,
        edgecolors='none',
    )
    ax.set_xlabel('Componente PCA 1')
    ax.set_ylabel('Componente PCA 2')
    ax.set_title('Segmentación exploratoria PCA + K-Means')
    ax.grid(alpha=0.15)
    fig.tight_layout()
    segment_path = FIGURES_DIR / '23_kmeans_segmentacion_exploratoria.png'
    fig.savefig(segment_path, dpi=180, bbox_inches='tight')
    plt.close(fig)

    pd.DataFrame({
        'n_clusters': list(cluster_range),
        'inertia': inertias,
    }).to_csv(RESULTS_DIR / 'kmeans_metodo_del_codo.csv', index=False)

    print(f'Gráfico del codo: {elbow_path}')
    print(f'Segmentación PCA/K-Means: {segment_path}')


if __name__ == '__main__':
    main()
