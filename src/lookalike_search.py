"""Pesquisa de semelhantes: top-k vizinhos de uma imagem de consulta numa vista de features.

Dois usos distintos:
  * recuperação de identidade (exclude_same_identity=False): a mesma pessoa pode aparecer
    nos vizinhos, e isso conta como acerto (precision@k de identidade);
  * look-alike (exclude_same_identity=True): as imagens da MESMA identidade são ignoradas
    na pesquisa, ficam só pessoas diferentes que se parecem. Precisa de `ids`, por isso só
    deve ser usado depois de as identidades serem reveladas (avaliação/análise).
Algoritmo: pesquisa exata por força bruta (distância a todas as imagens + ordenação).
"""
import numpy as np
import matplotlib.pyplot as plt


def _dist(Fm, i, metric):
    if metric == "cosine":
        A = Fm / (np.linalg.norm(Fm, axis=1, keepdims=True) + 1e-8)
        return 1 - A @ A[i]
    return np.linalg.norm(Fm - Fm[i], axis=1)


def topk(Fm, i, k=5, metric="euclidean", ids=None, exclude_same_identity=False):
    """Índices e distâncias dos k vizinhos mais próximos de i.
    Exclui sempre a própria imagem; com exclude_same_identity=True exclui todas as imagens
    com a mesma identidade que i (requer ids)."""
    d = _dist(Fm, i, metric).copy()
    d[i] = np.inf
    if exclude_same_identity:
        if ids is None:
            raise ValueError("exclude_same_identity=True requer ids")
        d[np.asarray(ids) == ids[i]] = np.inf
    idx = np.argsort(d)[:k]
    return idx, d[idx]


def topk_all(Fm, k=5, ids=None, exclude_same_identity=False):
    """topk para todas as imagens de uma vez (matriz N×k de índices), via matriz de distâncias.
    Equivalente a chamar topk(..., metric='euclidean') para cada i; usado nas métricas."""
    from sklearn.metrics import pairwise_distances
    D = pairwise_distances(Fm)
    np.fill_diagonal(D, np.inf)
    if exclude_same_identity:
        if ids is None:
            raise ValueError("exclude_same_identity=True requer ids")
        ids = np.asarray(ids)
        D[ids[:, None] == ids[None, :]] = np.inf
    part = np.argpartition(D, k, axis=1)[:, :k]
    order = np.argsort(np.take_along_axis(D, part, 1), axis=1)
    return np.take_along_axis(part, order, 1)


def panel(imgs, views, i, k=5, ids=None, path=None, metric="euclidean",
          exclude_same_identity=False, labels=None):
    """Uma linha por vista: consulta + k vizinhos.
    Sem exclusão e com ids: título verde 'mesma' / vermelho 'outra' (mesma identidade).
    Com exclusão: só aparecem pessoas diferentes; se `labels` (um texto por imagem, p. ex. a
    condição) for dado, é escrito por cima de cada vizinho."""
    fig, ax = plt.subplots(len(views), k + 1, figsize=(1.5 * (k + 1), 1.7 * len(views)), squeeze=False)
    for r, (v, Fm) in enumerate(views.items()):
        idx, _ = topk(Fm, i, k, metric, ids=ids, exclude_same_identity=exclude_same_identity)
        for c, j in enumerate([i, *idx]):
            a = ax[r, c]; a.imshow(imgs[j], cmap="gray" if imgs[j].ndim == 2 else None); a.set_xticks([]); a.set_yticks([])
            if c == 0:
                a.set_ylabel(v, fontsize=9); a.set_title("consulta" if labels is None else str(labels[i]), fontsize=7)
            elif exclude_same_identity:
                if labels is not None: a.set_title(str(labels[j]), fontsize=7)
            elif ids is not None:
                same = ids[j] == ids[i]; a.set_title("mesma" if same else "outra", fontsize=7, color="green" if same else "red")
    plt.tight_layout()
    if path: fig.savefig(path, dpi=100)
    plt.close(fig)
    return path
