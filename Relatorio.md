# Denoising autoencoder em Fashion-MNIST e STL-10: comparacao de funcoes de erro

## 1. Objetivo

O objetivo deste trabalho e estudar o efeito da funcao de erro no treino de um autoencoder convolucional para remocao de ruido. O modelo recebe imagens corrompidas com ruido gaussiano e tenta reconstruir a imagem limpa original.

Esta escolha permite explorar dois aspetos pedidos no enunciado:

- manipulacao dos datasets, criando pares artificiais `imagem ruidosa -> imagem limpa`;
- comparacao de diferentes perdas de reconstrucao.

O ponto de partida conceptual foi o notebook da aula sobre convolutional autoencoders. Nesse notebook, o denoising autoencoder e treinado com imagens MNIST corrompidas e com MSE como funcao de erro. Neste trabalho, a ideia e mantida, mas a experiencia e adaptada para Fashion-MNIST e STL-10, alargando ainda a comparacao para MSE, BCE e uma perda combinada L1 + SSIM.

## 2. Dataset

Foram usados dois datasets:

- Fashion-MNIST: imagens em escala de cinzento de tamanho 28x28. Este dataset funciona como baseline simples, proximo do MNIST usado na aula.
- STL-10: imagens reais RGB originalmente 96x96, redimensionadas para 64x64 no treino. Este dataset torna o problema visualmente mais interessante e mais dificil, porque contem cor, textura e objetos naturais.

Em ambos os casos, cada imagem limpa foi corrompida durante o treino com ruido gaussiano, seguido de `clamp` para manter os valores dos pixeis no intervalo `[0, 1]`.

## 3. Modelo

O modelo e um autoencoder convolucional:

- encoder: tres camadas convolucionais com reducao espacial;
- decoder: tres camadas convolucionais transpostas;
- ativacao final `sigmoid`, para produzir pixeis normalizados em `[0, 1]`.

Todas as experiencias usam a mesma familia de arquitetura e o mesmo otimizador. A variavel comparada dentro de cada dataset e apenas a funcao de erro. A diferenca entre datasets permite discutir como a mesma estrategia se comporta num caso simples em escala de cinzento e num caso RGB mais complexo.

## 4. Funcoes de erro

Foram comparadas tres perdas:

| Nome | Formula/ideia | Hipotese |
| --- | --- | --- |
| MSE | penaliza erro quadratico pixel a pixel | deve favorecer baixo erro medio, mas pode gerar imagens mais suavizadas |
| BCE | trata cada pixel normalizado como alvo probabilistico | e comum em autoencoders com saida sigmoid |
| L1 + SSIM | combina diferenca absoluta com semelhanca estrutural | deve preservar melhor contornos e estrutura visual |

## 5. Metricas

Foram usadas tres metricas:

- MSE: erro quadratico medio entre reconstrucao e imagem limpa;
- PSNR: metrica derivada do MSE, muito usada em reconstrucao/denoising;
- SSIM: mede semelhanca estrutural entre duas imagens.

## 6. Resultados

### Fashion-MNIST

Os resultados numericos abaixo correspondem a 15 epocas de treino, com `batch_size=128` e ruido gaussiano com desvio-padrao `0.35`.

| Perda | Epoca | MSE | PSNR | SSIM |
| --- | ---: | ---: | ---: | ---: |
| MSE | 15 | 0.00927 | 20.33 | 0.7158 |
| BCE | 15 | 0.00928 | 20.33 | 0.7312 |
| L1 + SSIM | 15 | 0.01009 | 19.96 | 0.7554 |

As imagens de comparacao sao guardadas em `outputs/fashion_mnist/<loss>/recon_epoch_*.png`. Em cada grelha, a primeira linha contem imagens limpas, a segunda imagens com ruido e a terceira as reconstrucoes.

### STL-10

No STL-10, as imagens RGB sao redimensionadas para 64x64 por razoes computacionais. Os resultados ficam guardados em `outputs/stl10/metrics.csv` e as grelhas de reconstrucao em `outputs/stl10/<loss>/recon_epoch_*.png`.

| Perda | Epoca | MSE | PSNR | SSIM |
| --- | ---: | ---: | ---: | ---: |
| MSE | 15 | 0.00715 | 21.46 | 0.5879 |
| BCE | 15 | 0.00769 | 21.14 | 0.5751 |
| L1 + SSIM | 15 | 0.00763 | 21.17 | 0.5994 |

## 7. Discussao e comparacao com trabalhos publicados

Vincent et al. introduziram os denoising autoencoders como forma de aprender representacoes robustas atraves da reconstrucao de entradas corrompidas. A experiencia deste trabalho segue essa ideia, mas aplicada diretamente a reconstrucao visual em Fashion-MNIST e STL-10.

Em relacao ao notebook da aula, este trabalho mantem a formulacao essencial do DAE: entrada corrompida, alvo limpo e treino por reconstrucao. A diferenca principal esta no objetivo experimental. A aula compara sobretudo o comportamento de um AE normal com um DAE e discute robustez a diferentes tipos de ruido. Aqui, o foco passa a ser a escolha da funcao de erro, mantendo fixos o modelo e o dataset para isolar esse efeito.

Creswell et al. discutem DAEs treinados com binary cross entropy e comparam esse criterio com o uso de MSE. Isto justifica a inclusao de BCE e MSE como duas perdas base.

Isola et al., no Pix2Pix, combinam uma perda adversarial com uma perda L1 para incentivar correspondencia entre imagem gerada e alvo. Embora este trabalho nao use GAN, a experiencia `L1 + SSIM` segue a mesma motivacao geral: nao depender apenas de erro quadratico pixel a pixel.

Wang et al. propuseram SSIM como alternativa perceptual a metricas puramente baseadas no erro, como MSE e PSNR. Por isso, SSIM e usado aqui tanto como metrica como parte de uma das funcoes de erro.

| Resultado observado neste trabalho | Comparacao com literatura |
| --- | --- |
| O treino com entrada ruidosa e alvo limpo permite recuperar parte da imagem original. | Consistente com Vincent et al., que apresentam DAEs como modelos treinados para reconstruir dados limpos a partir de versoes corrompidas. |
| MSE e BCE produzem resultados numericamente proximos. | Consistente com Creswell et al., que discutem MSE e BCE como perdas comuns em DAEs com pixeis normalizados. |
| L1 + SSIM nao minimiza melhor o MSE, mas melhora o SSIM. | Consistente com Wang et al., que defendem SSIM como metrica mais estrutural/perceptual do que MSE/PSNR. |
| A inclusao de L1 + SSIM segue a ideia de combinar criterios de reconstrucao em vez de depender apenas de erro pixel a pixel. | Relacionado com Pix2Pix, onde Isola et al. combinam uma perda aprendida/adversarial com L1 para melhorar correspondencia visual. |

## 8. Conclusao

Os resultados mostram que a escolha da funcao de erro altera o tipo de qualidade obtido nos dois datasets:

- Em Fashion-MNIST, MSE obteve o melhor MSE e o melhor PSNR, enquanto L1 + SSIM obteve claramente o melhor SSIM.
- Em STL-10, MSE e BCE ficaram muito proximos em MSE/PSNR, mas L1 + SSIM voltou a obter o melhor SSIM.
- O comportamento repetiu-se num dataset simples e num dataset RGB mais complexo, reforcando que a funcao de erro muda o tipo de reconstrucao aprendida.

Assim, se o objetivo for minimizar erro numerico pixel a pixel, MSE e a escolha mais adequada. Se o objetivo for qualidade visual/estrutural, a combinacao L1 + SSIM e mais interessante. Esta diferenca confirma a ideia central do trabalho: a funcao de erro nao e apenas um detalhe tecnico, porque muda o comportamento aprendido pelo autoencoder.

## Referencias

- Pascal Vincent, Hugo Larochelle, Yoshua Bengio, Pierre-Antoine Manzagol, "Extracting and composing robust features with denoising autoencoders", 2008.
- Antonia Creswell, Kai Arulkumaran, Anil A. Bharath, "On denoising autoencoders trained to minimise binary cross-entropy", 2017. https://arxiv.org/abs/1708.08487
- Phillip Isola, Jun-Yan Zhu, Tinghui Zhou, Alexei A. Efros, "Image-to-Image Translation with Conditional Adversarial Networks", 2016. https://arxiv.org/abs/1611.07004
- Zhou Wang, A. C. Bovik, H. R. Sheikh, E. P. Simoncelli, "Image quality assessment: from error visibility to structural similarity", 2004.
