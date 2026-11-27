"""Carregamento e normalização das imagens AR.

Nome do ficheiro: <sexo>-<pessoa>-<condição>.raw.jpg  (condição 1..26; 14..26 = 2ª sessão,
repetem as condições 1..13). Imagens originais 768x576 RGB, faces já centradas.
"""
import re
from pathlib import Path
import numpy as np
from PIL import Image

# Caixa de recorte fixa (esq, topo, dir, baixo) em píxeis 768x576: as faces do AR estão
# aproximadamente alinhadas, por isso não é usado um detetor (ver relatório).
CROP = (160, 30, 600, 510)
# Imagem com etiqueta provavelmente errada (w-006 só tem esta; é muito provavelmente da w-010, que não tem a 14).
EXCLUDE = frozenset({"w-006-14.raw.jpg"})
_PAT = re.compile(r"^([mw])-(\d+)-(\d+)\.raw\.jpg$")

COND_NAMES = {1: "neutro", 2: "sorriso", 3: "raiva", 4: "grito", 5: "luz esq.", 6: "luz dir.",
              7: "luz ambos", 8: "óculos sol", 9: "óculos+luz esq.", 10: "óculos+luz dir.",
              11: "cachecol", 12: "cachecol+luz esq.", 13: "cachecol+luz dir."}


def base_condition(conds):
    """Funde as duas sessões: 14..26 -> 1..13."""
    c = np.asarray(conds)
    return np.where(c > 13, c - 13, c)


def load_images(folder="data", size=(64, 64), color=False, crop=CROP, failed=None, exclude=EXCLUDE):
    """Devolve (imgs, names, ids, conds). imgs em [0,1], (N,H,W) ou (N,H,W,3).
    ids = inteiro por pessoa (sexo+nº); conds = condição 1..26. Ordem = ficheiros ordenados.
    Ficheiros que falham são ignorados e acrescentados à lista `failed` (se dada)."""
    imgs, names, ids, conds, keys = [], [], [], [], {}
    for f in sorted(Path(folder).glob("*.jpg")):
        if f.name in exclude:
            if failed is not None: failed.append((f.name, "excluída: etiqueta provavelmente errada"))
            continue
        m = _PAT.match(f.name)
        if not m:
            if failed is not None: failed.append((f.name, "nome inesperado"))
            continue
        try:
            im = Image.open(f).convert("RGB").crop(crop).resize(size, Image.BILINEAR)
            if not color: im = im.convert("L")
        except Exception as e:  # imagem corrompida
            if failed is not None: failed.append((f.name, str(e)))
            continue
        imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
        names.append(f.name)
        ids.append(keys.setdefault((m[1], m[2]), len(keys)))
        conds.append(int(m[3]))
    # ids em ordem alfabética de (sexo,pessoa) para serem reprodutíveis
    order = {k: i for i, k in enumerate(sorted(keys))}
    inv = {v: order[k] for k, v in keys.items()}
    return np.stack(imgs), names, np.array([inv[i] for i in ids]), np.array(conds)


def to_matrix(imgs, normalize=True):
    """(N,H,W[,3]) -> (N,D). normalize: cada imagem com média 0 e desvio 1 (reduz efeito
    do brilho global)."""
    X = np.asarray(imgs, dtype=np.float32).reshape(len(imgs), -1)
    if normalize:
        X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    return X
