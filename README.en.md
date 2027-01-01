# Baliza

*[Leia em português](README.md)*

Tells which parking spaces are free, using the video from a fixed camera. No
sensor in the floor, no new cabling, no construction work: the camera already
there for security frames dozens of spaces at once.

Coursework for the Computer Vision class, by Fabrício Júnio Almeida Dias,
Camila Pereira Raimundo, Luan Padilha Miranda, Kauã Limão Nunes and Lucas
Massamiti Tsuji.

```
baliza demonstracao                                   # runs the bundled package
baliza rodar demo/patios/ufpr04.mp4 --mapa demo/mapas/ufpr04.json --mostrar
baliza rodar 0 --mapa meu_patio.json --mostrar        # live camera
streamlit run painel/app.py                           # dashboard in the browser
baliza indicadores demo/historico/ufpr04.db           # how the lot was used
```

A window opens showing the lot with every space outlined, green for free and red
for occupied, with the count at the top. Space pauses, `q` quits.

## The three detectors, and why there are three

The system can decide occupancy in different ways, and the choice changes what
the program needs to know beforehand.

**Vehicle detector** (`--detector veiculos`, the default). Uses the general
YOLO11 weights, trained on COCO, and looks for cars, motorcycles, buses and
trucks. It then crosses each box with the outline of the spaces: a space with a
vehicle on it is occupied. It works in any lot with no training at all, and it is
the way to go if you just want to point the camera and see.

**Space detector** (`--detector vagas`). Uses the weights we trained on PKLot and
looks for the space itself, already classified. It costs one training run, and in
return it sees what the first one does not: a large lot photographed from far
away, where a car is twenty pixels wide and the general detector simply misses it.

**Classic detector** (`--detector classico`). Digital image processing, with no
neural network: it crops the polygon of the space, normalizes the lighting,
measures edges, texture and entropy, and decides with a calibrated threshold. It
exists because the professor asked for the problem to be solved with image
processing, leaving ready-made detection libraries as a last resort. The
historical offline comparison recorded 86.5% against 97.5% for YOLO, and a
measurement extraction time 155 times lower on CPU. It uses the mean and
deviation of **the whole sample from the test camera**, without labels
(transductive evaluation); these numbers were not obtained in online execution.
The runtime requires a JSON with global normalization, estimated on training data
only, and refuses the historical per-camera calibration. The full measurement,
with what it gains and what it loses, is in
[docs/DETECTOR-CLASSICO.md](docs/DETECTOR-CLASSICO.md) (in Portuguese).

To generate a compatible calibration and use it, keeping the historical results:

```
python treino/calibrar_pdi.py --normalizacao global --saida resultados/pdi-online
baliza rodar demo/patios/ufpr04.mp4 --mapa demo/mapas/ufpr04.json --detector classico --pesos resultados/pdi-online/pdi_calibracao.json
```

The linear combination and its threshold are chosen with training labels. Running
this pipeline does not guarantee the historical accuracy, nor a correct answer in
every frame; a global calibration needs its own evaluation.

You do not have to choose: each space map stores which detector works on that
camera, measured rather than guessed, and the program says which one it picked. If
the trained weights are not on disk, it falls back to the general detector instead
of failing.

There are two weight files, and the difference between them matters:

| File | Trained on | Where it runs |
|---|---|---|
| `modelos/vagas-experimento.pt` | PUCPR and UFPR04 only | UFPR04 and PUCPR in the demo; it answers "how much is lost on a camera never seen before" |
| `modelos/vagas.pt` | all three cameras | UFPR05 in the demo, the camera the other one never saw |

Taste does not decide: each map stores the file that measured best on *that*
camera, and the program prints which one it loaded at startup. On UFPR05 the
three-camera file scores 100.0% against 32.8% for the other; on PUCPR the order
flips, 98.0% against 66.3%, because the three-camera file trained for 18 epochs
and the other for 30.

The difference between the two is measured in
[docs/RESULTADOS.md](docs/RESULTADOS.md) (in Portuguese), with numbers by parking
lot and by weather. In short:

| | Training camera | Camera never seen |
|---|---|---|
| Vehicles, full frame | 70.2% | 98.1% |
| Vehicles, 3x2 windows | 87.7% | 99.2% |
| Spaces, trained on PKLot | 100.0% | 25.6% |

Accuracy per space, counting as an error any space the model could not read.

The trained model is unbeatable in the lot it was trained on and useless in
another: it did not learn to recognize a parking space, it learned the geometry of
those two lots. On eight photos from the unseen camera it returned 112 detections
for 319 spaces, with a median IoU of 0.05 against the true outline. That is why the
system defaults to the vehicle detector and not to the trained one.

## The demo package

The three videos in `demo/patios/` are a full day from each camera, assembled from
the PKLot photos taken every five minutes. The maps come along, plus three single
photos per camera and the annotated videos in `demo/anotado/`.

| Camera | Day | Spaces | Frames | Accuracy on the day |
|---|---|---|---|---|
| UFPR04 | 2013-01-17 | 28 | 123 | 99.9% |
| UFPR05 | 2013-03-13 | 40 | 83 | 100.0% |
| PUCPR | 2012-10-29 | 100 | 161 | 98.0% |

**All three days are odd on purpose.** Even days are training data in
`treino/divisao.py`, so a demo on an even day would measure the model's memory and
not its accuracy. `resultados/validacao_final.json` records the day of each camera
and a `dia_no_treino` field, so you can check this without trusting the text.

One measured caveat, so the number is not inflated: the PKLot XML sometimes leaves
a space unannotated in a frame, and a reading with no ground truth does not count.
This affects 0.99% of the pairs on UFPR04 and 0.04% on the other two, and it is
recorded under `sem_gabarito` in the same file.

## How the lot was used

The history answers more than "how many spaces are free". The `indicadores` command and the
dashboard show when the lot fills up, how long cars stay and which spaces nobody uses.

![Hourly occupancy at PUCPR according to each detector](docs/figuras/indicadores-pucpr.svg)

The figure is also the best reason to measure a detector before trusting it. Same lot, same day:
the detector that gets 98.0% of the spaces right found an average occupancy of 67.8%. The one
that gets 43.5% right found 12.5%, with thirty spaces nobody would have used and the peak at the
time the lot empties. The full account is in [docs/INDICADORES.md](docs/INDICADORES.md) (in
Portuguese).

## The space map

The system needs to know where each space is in the frame. That is a JSON file with
the outline of each one, drawn once per camera:

```json
{
  "camera": "UFPR04",
  "vagas": [
    {"id": "1", "setor": "A", "contorno": [[720, 549], [805, 665], [715, 698], [644, 582]]}
  ]
}
```

For the PKLot cameras the map comes straight from the dataset, which already has the
outline of each space in its XML:

```
baliza mapa-do-pklot dados/PKLot --estacionamento UFPR04 --saida demo/mapas/ufpr04.json
```

## Installing

Python 3.12. A GPU is not required to run it, only to train.

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e .[painel,dev]
```

`pip install -e .` brings the CPU version of PyTorch. To train, first install the
CUDA version that matches your card:

```
pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision
```

## Reproducing the results

The PKLot dataset is public and 4.9 GB in size. One command downloads it, another
extracts it:

```
curl -L -o dados/PKLot.tar.gz https://www.inf.ufpr.br/vri/databases/PKLot.tar.gz
tar -xzf dados/PKLot.tar.gz --wildcards "PKLot/PKLot/*" -C dados
```

Then:

```
python treino/divisao.py dados/PKLot            # checks the train/validation/test split
python treino/montar_demo.py --parte videos     # builds the demo package
python treino/calibrar.py --amostras 120        # picks the coverage threshold
python treino/exportar_yolo.py --por-dia 25     # PKLot -> YOLO format
python treino/treinar.py --epocas 30            # fine-tunes YOLO11n
python treino/avaliar.py --conjunto teste       # measures on the parking lot never seen
```

The split is **by camera and by day**, not random. The dataset photographs the same
lot every five minutes: with a random split the 10:05 photo lands in training and
the 10:10 one in test, the number goes up and means nothing. Training and validation
come from PUCPR and UFPR04, on alternating days; the test set is the whole of
UFPR05, a camera the model never saw.

The complementary protocol `conjunto_completo`, used by the three-camera demo model,
uses even days for training, days 1, 5, 9… for validation and days 3, 7, 11… for
test. On 2026-10-11 a flaw was fixed that alternated **photos**, which let validation
and test share the same day. The historical weights and numbers of that protocol were
not recalculated and are not an independent test evaluation; they require a new
export, training and evaluation. The main per-camera protocol described above did not
use this complementary split. The demo accuracies also took part in choosing the
weights per camera, so they describe the demo and do not estimate how well it
generalizes to other days or cameras.

The exporter requires an empty output folder, to prevent photos from a previous split
from staying in the wrong partitions. For the corrected full protocol use, for
example, `--completo --saida dados/yolo-completo-corrigido` and train with the new
`pklot.yaml`. The historical directories and weights are preserved.

## Tests

```
pytest                      # the whole suite, 241 tests
pytest -m "not lento"       # skips the 2 that load the real model
pytest --cov                # with coverage
```

## Privacy

The system stores the state of each space as a line, never the frame. A photo of a
parking lot may show readable license plates, and a plate identifies a person
indirectly. The annotated video only exists when someone asks for it with `--gravar`, and
a file sent to the dashboard is deleted as soon as it has been read.

## Dataset

ALMEIDA, P. R. L.; OLIVEIRA, L. S.; BRITTO JR., A. S.; SILVA JR., E. J.;
KOERICH, A. L. **PKLot: a robust dataset for parking lot classification**.
Expert Systems with Applications, v. 42, n. 11, p. 4937-4949, 2015.
CC BY 4.0 license.

## Team

- Camila Pereira Raimundo
- Fabrício Júnio Almeida Dias
- Kauã Limão Nunes
- Luan Padilha Miranda
- Lucas Massamiti Tsuji
