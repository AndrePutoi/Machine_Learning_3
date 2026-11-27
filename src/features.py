"""Vistas de features: pixels, PCA/eigenfaces, HOG (descritor local)
e (opcional) embeddings pré-treinados."""
import numpy as np
from sklearn.decomposition import PCA

from preprocessing import to_matrix


def raw_pixels(imgs):
    return to_matrix(imgs, normalize=True)


def pca_features(imgs, n_components=50, whiten=False):
    X = to_matrix(imgs, normalize=True)
    pca = PCA(n_components=n_components, whiten=whiten, random_state=0)
    Z = pca.fit_transform(X)  # não usa labels
    return Z, pca


def eigenfaces(pca, shape):
    return pca.components_.reshape(-1, *shape[:2])


def hog_features(imgs, pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
    from skimage.feature import hog
    feats = [hog(im if im.ndim == 2 else im.mean(-1),
                 pixels_per_cell=pixels_per_cell,
                 cells_per_block=cells_per_block) for im in imgs]
    return np.stack(feats)


def lbp_features(imgs, P=8, R=1, grid=(4, 4)):
    from skimage.feature import local_binary_pattern
    out = []
    for im in imgs:
        g = (im if im.ndim == 2 else im.mean(-1))
        lbp = local_binary_pattern((g * 255).astype(np.uint8), P, R, "uniform")
        h, w = lbp.shape
        hist = []
        for i in range(grid[0]):
            for j in range(grid[1]):
                blk = lbp[i*h//grid[0]:(i+1)*h//grid[0], j*w//grid[1]:(j+1)*w//grid[1]]
                hist.append(np.bincount(blk.astype(int).ravel(), minlength=P + 2) / blk.size)
        out.append(np.concatenate(hist))
    return np.stack(out)


def deep_embeddings(imgs, model="facenet", cache_dir="results", batch_size=32, device=None):
    """Embeddings pré-treinados (precisa de torch; ver requirements-embeddings.txt).

    model:
      "facenet" -> InceptionResnetV1 (VGGFace2), 512-d, treinado para IDENTIDADE.
      "dino"    -> DINOv2-small (CLS token), 384-d, genérico: semelhança VISUAL.
    imgs: (N,H,W) cinzento ou (N,H,W,3) cor, em [0,1]. Para melhor qualidade carregar
    com load_images(size=(160,160), color=True). Resultado L2-normalizado e guardado em
    cache (apagar o .npy se mudares as imagens/preprocessing).
    """
    from pathlib import Path
    cache = Path(cache_dir) / f"emb_{model}_{len(imgs)}.npy"
    if cache.exists():
        return np.load(cache)

    import torch
    import torch.nn.functional as Fn

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.from_numpy(np.asarray(imgs, dtype=np.float32))
    if x.ndim == 3:                      # cinzento -> replicar 3 canais
        x = x.unsqueeze(-1).repeat(1, 1, 1, 3)
    x = x.permute(0, 3, 1, 2)            # NCHW

    if model == "facenet":
        from facenet_pytorch import InceptionResnetV1
        net, size = InceptionResnetV1(pretrained="vggface2").eval().to(device), 160
        prep = lambda b: (Fn.interpolate(b, size=size, mode="bilinear", align_corners=False) - 0.5) / 0.5
        fwd = lambda b: net(b)
    elif model == "dino":
        from transformers import AutoModel
        net = AutoModel.from_pretrained("facebook/dinov2-small").eval().to(device)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        prep = lambda b: (Fn.interpolate(b, size=224, mode="bilinear", align_corners=False) - mean) / std
        fwd = lambda b: net(pixel_values=b).last_hidden_state[:, 0]
    else:
        raise ValueError(f"modelo desconhecido: {model}")

    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            b = x[i:i + batch_size].to(device)
            out.append(fwd(prep(b)).cpu().numpy())
    E = np.concatenate(out)
    E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-8

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, E)
    return E


VIEWS = {
    "pixels": lambda imgs: raw_pixels(imgs),
    "pca": lambda imgs: pca_features(imgs)[0],
    "hog": lambda imgs: hog_features(imgs),
    "lbp": lambda imgs: lbp_features(imgs),
}
