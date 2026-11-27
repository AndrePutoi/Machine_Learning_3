# Projeto 3 — Aprendizagem não supervisionada em faces AR

Pergunta: conseguem modelos não supervisionados descobrir grupos de identidade e pessoas visualmente parecidas sem usar labels no ajuste?

**Tudo (execução, observações, decisões e conclusões) está em `analysis_run.ipynb`**. Relatórios em `docs/`: planeamento, conclusão, achados. Nota ética: `ETHICS.md`.

## Entregáveis
- **`analysis_run.ipynb`**: o notebook final, executado, com todas as observações, decisões e conclusões. É este que tem tudo.
- `src/` (código reutilizável), `requirements*.txt`, `ETHICS.md`, `docs/` (relatórios), `results/` (CSV, figuras e embeddings em cache).

## Dataset
AR Face Database (https://www.di.ubi.pt/~hugomcp/ml/AR_jpg.zip): 3315 JPG 768×576 RGB, 136 pessoas (a imagem `w-006-14`, mal etiquetada, é excluída em `preprocessing.EXCLUDE`: o notebook usa **3314 imagens e 135 pessoas**), condição 1–26 (neutro, expressões, luz, óculos de sol, cachecol; 14–26 = 2.ª sessão). `w-006` só tem 1 imagem e `w-010` tem 25 (restantes 13 ou 26).

## Pré-processamento
Recorte fixo (160,30,600,510) → 64×64, intensidade [0,1], cada imagem normalizada (média 0, desvio 1) ao criar a matriz. Sem detetor facial (faces já centradas; justificado no notebook). Cinzento vs cor comparado no §1; falhas listadas (nenhuma).

## Estrutura
```
analysis_run.ipynb  notebook final, executado, com notas e decisões
src/                preprocessing.py features.py clustering.py lookalike_search.py
data/raw/           AR_jpg.zip         data/AR_jpg/  imagens extraídas
results/            CSVs e figuras geradas
docs/               enunciado + relatórios
```

## Reprodução
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name ml3 --display-name "Python (ml3)"
mkdir -p data/raw data/AR_jpg && cp AR_jpg.zip data/raw/      # ou descarregar do link acima
unzip -j data/raw/AR_jpg.zip 'AR_jpg/*.jpg' -d data/AR_jpg
jupyter nbconvert --to notebook --execute analysis_run.ipynb --ExecutePreprocessor.kernel_name=ml3 --ExecutePreprocessor.timeout=-1 --output analysis_run_reexec.ipynb
```
Seed fixa = 0. Duração ~15–30 min em CPU (o carregamento inicial é cacheado em `results/cache_gray64.npz`). 
### Embeddings pré-treinados (§5b, opcionais)
O notebook calcula-os sozinho: `features.deep_embeddings` guarda o resultado em `results/emb_<modelo>_3314.npy` e reutiliza-o se existir (apagar o `.npy` força o recálculo).
```bash
pip install -r requirements-embeddings.txt   # torch 2.2.2, transformers 4.44.2, facenet-pytorch
```
- Precisa de internet na 1.ª execução para descarregar pesos: FaceNet/VGGFace2 (~107 MB, GitHub) e DINOv2-small (HuggingFace).
- Corre em CPU (alguns minutos por modelo). Sem `torch` instalado, a §5b é saltada e o resto corre igual.
- Versões fixas por incompatibilidade: `facenet-pytorch` exige torch<2.3 e o `transformers` 5.x exige torch>=2.6 (por isso `transformers` 4.x).

### Pesquisa de look-alike
`src/lookalike_search.py`: `topk(..., ids, exclude_same_identity=True)` ignora todas as imagens da mesma identidade (só pessoas diferentes); por defeito só exclui a própria imagem (recuperação de identidade). Usa identidades, por isso só depois de reveladas (§4 em diante).
