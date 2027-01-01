# Baliza

*[Read this in English](README.en.md)*

Diz quais vagas de um estacionamento estão livres, a partir do vídeo de uma
câmera fixa. Sem sensor no piso, sem cabo novo, sem obra: a câmera que já
está lá por causa da segurança enquadra dezenas de vagas ao mesmo tempo.

Trabalho da disciplina de Visão Computacional, feito por Fabrício Júnio
Almeida Dias, Camila Pereira Raimundo, Luan Padilha Miranda, Kauã Limão
Nunes e Lucas Massamiti Tsuji

```
baliza demonstracao                                   # roda o pacote que vem junto
baliza rodar demo/patios/ufpr04.mp4 --mapa demo/mapas/ufpr04.json --mostrar
baliza rodar 0 --mapa meu_patio.json --mostrar        # camera ao vivo
streamlit run painel/app.py                           # painel no navegador
baliza indicadores demo/historico/ufpr04.db           # como o pátio foi usado
```

Uma janela abre mostrando o pátio com cada vaga contornada, verde para livre
e vermelho para ocupada, e o placar no alto. Espaço pausa, `q` encerra.

## Os três detectores, e por que existem três

O sistema decide a ocupação de duas maneiras diferentes, e a escolha muda o
que o programa precisa saber de antemão.

**Detector de veículos** (`--detector veiculos`, é o padrão). Usa os pesos
gerais do YOLO11, treinados no COCO, e procura carro, moto, ônibus e
caminhão. Depois cruza cada caixa encontrada com o contorno das vagas: vaga
com veículo em cima está ocupada. Funciona em qualquer pátio sem treino
nenhum, e é o caminho para quem só quer apontar a câmera e ver.

**Detector de vagas** (`--detector vagas`). Usa os pesos que treinamos no
PKLot e procura a vaga em si, já classificada. Custa um treino, e em troca
enxerga o que o primeiro não enxerga: pátio grande fotografado de longe, onde
o carro tem vinte pixels e o detector geral simplesmente não o vê.

**Detector clássico** (`--detector classico`). Processamento digital de
imagens, sem rede neural: recorta o polígono da vaga,
normaliza a iluminação, mede borda, textura e entropia, e decide por um limiar
calibrado. Existe porque o professor pediu que o problema fosse resolvido com
PDI e que biblioteca pronta de detecção entrasse só em último caso. A comparação
histórica offline registrou 86,5% contra 97,5% do YOLO e tempo de extração de
medidas 155 vezes menor na CPU. Ela usa média e desvio de **toda a amostra da
câmera de teste**, sem rótulos (avaliação transdutiva); esses números não foram
obtidos na execução online. O runtime exige um JSON com normalização global,
estimada apenas no treino, e recusa a calibração histórica por câmera. A
medição inteira, com o que ele ganha e o que ele perde, está em
[docs/DETECTOR-CLASSICO.md](docs/DETECTOR-CLASSICO.md).

Para gerar uma calibração compatível e usá-la, preservando os resultados
históricos:

```
python treino/calibrar_pdi.py --normalizacao global --saida resultados/pdi-online
baliza rodar demo/patios/ufpr04.mp4 --mapa demo/mapas/ufpr04.json --detector classico --pesos resultados/pdi-online/pdi_calibracao.json
```

A combinação linear e seu limiar são escolhidos usando rótulos de treino.
Executar esse pipeline não garante a acurácia histórica nem acerto em todos os
quadros; uma calibração global precisa de sua própria avaliação.

Não é preciso escolher: cada mapa de vagas guarda qual detector funciona
naquela câmera, medido e não chutado, e o programa avisa qual escolheu. Se os
pesos treinados não estiverem em disco, ele cai no detector geral em vez de
falhar.

São dois arquivos de pesos, e a diferença entre eles importa:

| Arquivo | Treinado com | Onde roda |
|---|---|---|
| `modelos/vagas-experimento.pt` | só PUCPR e UFPR04 | UFPR04 e PUCPR na demonstração, e é o que responde "quanto se perde numa câmera nunca vista" |
| `modelos/vagas.pt` | as três câmeras | UFPR05 na demonstração, que é a câmera que o outro nunca viu |

Quem escolhe não é o gosto: cada mapa guarda o arquivo que mediu melhor
*naquela* câmera, e o programa imprime qual carregou ao iniciar. Na UFPR05 o
de três câmeras marca 100,0% contra 32,8% do outro; na PUCPR a ordem inverte,
98,0% contra 66,3%, porque o de três câmeras treinou 18 épocas e o outro 30.

A diferença entre os dois está medida em [docs/RESULTADOS.md](docs/RESULTADOS.md),
com número por estacionamento e por clima. O resumo:

| | Câmera do treino | Câmera nunca vista |
|---|---|---|
| Veículos, quadro inteiro | 70,2% | 98,1% |
| Veículos, janelas 3x2 | 87,7% | 99,2% |
| Vagas, treinado no PKLot | 100,0% | 25,6% |

Acurácia por vaga, contando como erro a vaga que o modelo não conseguiu ler.

O modelo treinado é imbatível no pátio em que treinou e inútil em outro: ele
não aprendeu a reconhecer vaga, aprendeu a geometria daqueles dois pátios. Em
oito fotos da câmera nunca vista ele devolveu 112 detecções para 319 vagas,
com IoU mediana de 0,05 contra o contorno verdadeiro. Por isso o padrão do
sistema é o detector de veículos, e não o treinado.

## O pacote de demonstração

Os três vídeos de `demo/patios/` são um dia inteiro de cada câmera, montado a
partir das fotos de cinco em cinco minutos do PKLot. Junto vêm os mapas, três
fotos avulsas por câmera e os vídeos já anotados em `demo/anotado/`.

| Câmera | Dia | Vagas | Quadros | Acurácia no dia |
|---|---|---|---|---|
| UFPR04 | 17/01/2013 | 28 | 123 | 99,9% |
| UFPR05 | 13/03/2013 | 40 | 83 | 100,0% |
| PUCPR | 29/10/2012 | 100 | 161 | 98,0% |

**Os três dias são ímpares de propósito.** Dia par é treino em
`treino/divisao.py`, então demonstrar num dia par mediria a memória do modelo e
não o acerto dele. `resultados/validacao_final.json` registra o dia de cada
câmera e um campo `dia_no_treino` para poder conferir isso sem acreditar no
texto.

Uma ressalva medida, para não inflar o número: o XML do PKLot às vezes deixa de
anotar uma vaga num quadro, e leitura sem gabarito não entra na conta. Isso
atinge 0,99% dos pares na UFPR04 e 0,04% nas outras duas, e está registrado em
`sem_gabarito` no mesmo arquivo.

## Como o pátio foi usado

O histórico responde a mais do que "quantas vagas estão livres". O comando `indicadores` e o
painel mostram a que horas enche, quanto tempo o carro fica e que vaga ninguém usa.

![Ocupação por hora na PUCPR segundo cada detector](docs/figuras/indicadores-pucpr.svg)

A figura é também o melhor motivo para medir o detector antes de confiar nele. No mesmo pátio e
no mesmo dia, o detector que acerta 98,0% das vagas encontrou ocupação média de 67,8%. O que
acerta 43,5% encontrou 12,5%, com trinta vagas que ninguém teria usado e o pico na hora em que o
pátio esvazia. A conta inteira está em [docs/INDICADORES.md](docs/INDICADORES.md).

## O mapa de vagas

O sistema precisa saber onde fica cada vaga no quadro. Isso é um arquivo
JSON com o contorno de cada uma, desenhado uma vez por câmera:

```json
{
  "camera": "UFPR04",
  "vagas": [
    {"id": "1", "setor": "A", "contorno": [[720, 549], [805, 665], [715, 698], [644, 582]]}
  ]
}
```

Para as câmeras do PKLot o mapa sai pronto da própria base, que já traz o
contorno de cada vaga no XML:

```
baliza mapa-do-pklot dados/PKLot --estacionamento UFPR04 --saida demo/mapas/ufpr04.json
```

## Instalar

Python 3.12. A GPU não é obrigatória para rodar, só para treinar.

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e .[painel,dev]
```

O `pip install -e .` traz o PyTorch na versão de CPU. Para treinar, instale
antes a versão com CUDA que combina com a sua placa:

```
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
```

## Reproduzir os resultados

A base PKLot é pública e tem 4,9 GB. Um comando baixa, outro extrai:

```
curl -L -o dados/PKLot.tar.gz https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
tar -xzf dados/PKLot.tar.gz --wildcards "PKLot/PKLot/*" -C dados
```

Depois:

```
python treino/divisao.py dados/PKLot            # confere a divisao treino/validacao/teste
python treino/montar_demo.py --parte videos     # monta o pacote de demonstracao
python treino/calibrar.py --amostras 120        # escolhe o limiar de cobertura
python treino/exportar_yolo.py --por-dia 25     # PKLot -> formato YOLO
python treino/treinar.py --epocas 30            # ajuste fino do YOLO11n
python treino/avaliar.py --conjunto teste       # mede no estacionamento nunca visto
```

A divisão é **por câmera e por dia**, e não aleatória. A base fotografa o
mesmo pátio de cinco em cinco minutos: com divisão aleatória a foto das
10h05 cai no treino e a das 10h10 no teste, o número sobe e não quer dizer
nada. Treino e validação saem da PUCPR e da UFPR04, em dias alternados; o
teste é a UFPR05 inteira, uma câmera que o modelo nunca viu.

O protocolo complementar `conjunto_completo`, usado pelo modelo de demonstração
das três câmeras, separa dias pares para treino, dias 1, 5, 9… para validação e
dias 3, 7, 11… para teste. Em 11/10/2026 foi corrigida uma falha que alternava
**fotos**, permitindo que validação e teste compartilhassem o mesmo dia.
Os pesos e números históricos desse protocolo não foram recalculados e não
constituem uma avaliação independente de teste; exigem nova exportação, treino
e avaliação. O protocolo principal por câmera descrito acima não usava essa
divisão complementar. As acurácias da demonstração também participaram da
escolha de pesos por câmera, portanto descrevem a demonstração, sem servir
como estimativa de generalização para outros dias ou câmeras.

O exportador exige uma pasta de saída vazia para impedir que fotos de uma
divisão anterior permaneçam em partições erradas. Para o protocolo completo
corrigido, use, por exemplo, `--completo --saida dados/yolo-completo-corrigido`
e treine com o novo `pklot.yaml`. Os diretórios e pesos históricos são preservados.

## Testes

```
pytest                      # a suíte inteira, 241 testes
pytest -m "not lento"       # pula os 2 que carregam o modelo de verdade
pytest --cov                # com cobertura
```

## Privacidade

O sistema grava a linha de estado da vaga, nunca o quadro. Foto de pátio
pode ter placa legível, e placa identifica pessoa por caminho indireto. O
vídeo anotado só existe quando alguém pede com `--gravar`, e o arquivo enviado
ao painel é apagado assim que a leitura termina.

As decisões do projeto, com o que cada uma custa, estão em [docs/adr](docs/adr).

## Base de dados

ALMEIDA, P. R. L.; OLIVEIRA, L. S.; BRITTO JR., A. S.; SILVA JR., E. J.;
KOERICH, A. L. **PKLot: a robust dataset for parking lot classification**.
Expert Systems with Applications, v. 42, n. 11, p. 4937-4949, 2015.
Licença CC BY 4.0.

## Integrantes

- Camila Pereira Raimundo
- Fabrício Júnio Almeida Dias
- Kauã Limão Nunes
- Luan Padilha Miranda
- Lucas Massamiti Tsuji
