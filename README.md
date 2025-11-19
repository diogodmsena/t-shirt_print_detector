# T-Shirt Print Detector (Detecção de Estampas)

Este projeto utiliza a arquitetura YOLOv8 para detectar e localizar a região de estampas em camisetas. O pipeline inclui scripts para preparação de dataset, treinamento, validação, verificação de sanidade de labels e inferência otimizada.

## 📋 Requisitos

O projeto foi desenvolvido em Python. As principais dependências incluem `ultralytics`, `torch`, `opencv-python` e `numpy`.

* **Python:** 3.8 ou superior
* **CUDA:** Recomendado para treinamento (se disponível na GPU)

## 🚀 Instalação

1.  Clone o repositório.
2.  Crie um ambiente virtual (recomendado):
    ```bash
    python -m venv venv
    source venv/bin/activate  # Linux/Mac
    # ou
    venv\Scripts\activate     # Windows
    ```
3.  Instale as dependências listadas:
    ```bash
    pip install -r requirements.txt
    ```

## 📂 Estrutura de Dados

O projeto espera que as imagens originais estejam em um diretório de origem (definido nas configurações como `DATASET_SRC`). O script de preparação irá gerar a estrutura `dataset_yolo/` automaticamente.

## 🛠️ Utilização

### 1. Preparação do Dataset
Organiza as imagens raw e labels em pastas de treino, validação e teste no formato exigido pelo YOLO. Ele busca labels `.txt` ao lado da imagem ou em um diretório específico.

```bash
python -m scripts.prepare_dataset --train_ratio 0.8 --val_ratio 0.1 --seed 42
```

*Argumentos opcionais:* `--labels_dir` (se os txts estiverem separados).

### 2\. Sanity Check (Verificação)

Antes de treinar, verifique se todas as imagens possuem labels válidos e se não há arquivos corrompidos ou vazios.

```bash
python -m scripts.sanity_check_labels
```

### 3\. Treinamento

Inicia o fine-tuning do modelo YOLOv8 (default: `yolov8s.pt`) para a detecção de estampas.

```bash
python -m scripts.train_yolo --config configs/train.yaml
```

*O script utiliza configurações definidas em `configs/data.yaml` e `configs/hyp_estampas.yaml`.*

### 4\. Validação e Teste

Avalie o desempenho do modelo treinado.

  * **Validação:**
    ```bash
    python -m scripts.validate_yolo --weights runs/detect/train/weights/best.pt
    ```
  * **Teste (Split final):**
    ```bash
    python -m scripts.test_yolo --weights runs/detect/train/weights/best.pt
    ```

### 5\. Inferência e Otimização

#### Calibragem (Grid Search)

Varre diferentes limiares de Confiança e IOU no conjunto de validação para descobrir qual combinação gera mais detecções válidas.

```bash
python -m scripts.grid_search_infer --images_dir dataset_yolo/images/val
```

#### Inferência em Imagem Única

Realiza a detecção em uma imagem específica, seleciona a melhor caixa (bounding box) e exibe o resultado visualmente.

```bash
python -m scripts.infer_single --weights runs/detect/train/weights/best.pt --image caminho_da_imagem/001.jpg 
```

*Estratégias disponíveis:* `confidence` (maior confiança) ou `area` (maior caixa).

### 6\. Exportação

Exporta o modelo treinado para produção (TorchScript ou ONNX).

```bash
python -m scripts.export_best --format onnx
```

-----

**Nota:** Certifique-se de que o arquivo `src/utils/paths.py` esteja configurado corretamente com os caminhos absolutos ou relativos do seu sistema.
