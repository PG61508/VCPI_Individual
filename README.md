# Trabalho individual 2 - Autoencoders

## Tema proposto

Explorar um **denoising convolutional autoencoder** em Fashion-MNIST e STL-10, comparando diferentes funcoes de erro para reconstruir imagens corrompidas por ruido.

O problema e adequado ao enunciado porque:

- usa um autoencoder num problema de reconstrucao;
- explora funcoes de erro diferentes;
- manipula os datasets ao criar pares `imagem com ruido -> imagem limpa`;
- compara um dataset simples em escala de cinzento com um dataset RGB de melhor qualidade visual;
- permite comparar resultados quantitativamente e visualmente;
- liga diretamente a ideias usadas em Pix2Pix, onde a escolha da perda de reconstrucao influencia nitidez e fidelidade.

## Experiencias

O script `train_autoencoder.py` permite escolher entre dois datasets:

1. `fashion_mnist`: imagens 28x28 em escala de cinzento, bom para treino rapido e comparacao com a aula.
2. `stl10`: imagens RGB originalmente 96x96, redimensionadas para 64x64 por defeito, com melhor qualidade visual.

Para cada dataset, o script treina o mesmo modelo com tres perdas:

1. `mse`: erro quadratico medio.
2. `bce`: binary cross entropy pixel a pixel.
3. `l1_ssim`: combinacao entre L1 e uma penalizacao baseada em SSIM.

As metricas guardadas sao:

- `mse`
- `psnr`
- `ssim`

Os resultados sao escritos em:

- `outputs/<dataset>/metrics.csv`
- `outputs/<dataset>/<loss>/recon_epoch_*.png`
- `outputs/<dataset>/<loss>/model.pt`

## Como correr

### Requisitos

```powershell
pip install -r requirements.txt
```

### Opcao recomendada: Anaconda/Jupyter

Abre `trabalho_autoencoder.ipynb` no Jupyter/Anaconda e escolhe o teu kernel habitual. O notebook contem:

- descricao da estrategia;
- celulas para executar o treino;
- leitura automatica das metricas;
- visualizacao das reconstrucoes;
- discussao e referencias para o relatorio.

Se o teu kernel Anaconda ja tiver `torch`, `torchvision`, `pandas`, `pillow` e `IPython`, basta correr as celulas por ordem.

Para reproduzir todos os resultados, corre o notebook duas vezes, alterando a variavel `DATASET`:

```python
DATASET = "fashion_mnist"
```

e depois:

```python
DATASET = "stl10"
```

O script descarrega automaticamente os datasets com `download=True` e cria automaticamente as pastas `outputs/<dataset>/`.

### Opcao por terminal

```powershell
python train_autoencoder.py --dataset fashion_mnist --epochs 15 --batch-size 128
```

Para correr com STL-10:

```powershell
python train_autoencoder.py --dataset stl10 --epochs 15 --batch-size 64
```

Para uma execucao rapida:

```powershell
python train_autoencoder.py --dataset stl10 --epochs 1 --batch-size 16 --max-train-batches 50 --max-test-batches 10
```

## Estrutura sugerida do relatorio

1. Problema escolhido e motivacao.
2. Datasets e manipulacao aplicada: Fashion-MNIST/STL-10 com ruido gaussiano.
3. Arquitetura do autoencoder.
4. Funcoes de erro comparadas.
5. Resultados quantitativos: tabela com MSE, PSNR e SSIM.
6. Resultados visuais: imagens originais, ruidosas e reconstruidas.
7. Discussao com comparacao a trabalhos publicados.
8. Conclusao.
