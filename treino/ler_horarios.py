"""Recupera o horário de cada foto a partir do carimbo gravado no vídeo.

    python treino/ler_horarios.py

O histórico da demonstração guarda a hora em que o programa rodou, e não a hora em que
a câmera fotografou. O horário verdadeiro está escrito no canto de cada quadro, pela
`montar_demo.py`. Como a fonte, o tamanho e a posição são conhecidos, não é preciso
reconhecer texto: cada dígito é comparado com os dez desenhos possíveis.

O histórico só é alterado se a primeira e a última foto baterem com
`demo/relatorio.json`, se os horários crescerem do começo ao fim e se todos os intervalos
forem múltiplos de cinco minutos, que é o ritmo da câmera.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from baliza.registro import Registro  # noqa: E402

DEMO = RAIZ / "demo"
HISTORICO = DEMO / "historico"

FONTE, ESCALA, MARGEM, BASE = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 12, 14
MODELO = "0000-00-00 00 00 00"
FORMATO = "%Y-%m-%d %H %M %S"
ALTURA_FAIXA = 30
POSICOES_DA_HORA = (11, 12, 14, 15, 17, 18)
DIA = 24 * 60 * 60

# O PKLot tem uma foto a cada cinco minutos, com um segundo de folga. Falta foto em
# alguns momentos, e aí o intervalo é um múltiplo disso.
RITMO = 300
PASSOS_DA_CAMERA = (RITMO, RITMO + 1)
FOLGA = 2
DESEMPATE = 0.2


def desenhar(texto: str, largura: int) -> np.ndarray:
    """A faixa de baixo do quadro só com o carimbo, branco no preto."""
    faixa = np.zeros((ALTURA_FAIXA, largura), dtype=np.uint8)
    cv2.putText(
        faixa, texto, (MARGEM, ALTURA_FAIXA - BASE), FONTE, ESCALA, 255, 1, cv2.LINE_AA
    )
    return faixa


def _semelhanca(recorte: np.ndarray, desenho: np.ndarray) -> float:
    a = recorte.astype(float) - recorte.mean()
    b = desenho.astype(float) - desenho.mean()
    divisor = float(np.sqrt((a**2).sum() * (b**2).sum()))
    return float((a * b).sum()) / divisor if divisor else 0.0


def notas_dos_digitos(faixa: np.ndarray) -> np.ndarray:
    """Seis linhas (HHMMSS) por dez colunas: o quanto cada dígito combina com a imagem."""
    largura = faixa.shape[1]
    notas = np.zeros((6, 10))
    for linha, posicao in enumerate(POSICOES_DA_HORA):
        antes, depois = MODELO[:posicao], MODELO[posicao + 1 :]
        x0 = MARGEM + cv2.getTextSize(antes, FONTE, ESCALA, 1)[0][0] - 1
        x1 = MARGEM + cv2.getTextSize(antes + "0", FONTE, ESCALA, 1)[0][0] + 1
        for digito in range(10):
            desenho = desenhar(f"{antes}{digito}{depois}", largura)
            notas[linha, digito] = _semelhanca(faixa[:, x0:x1], desenho[:, x0:x1])
    return notas


def notas_dos_segundos(notas: np.ndarray) -> np.ndarray:
    """Nota de cada um dos 86.400 segundos do dia, pela soma dos seis dígitos."""
    segundos = np.arange(DIA)
    hora, minuto, segundo = segundos // 3600, segundos // 60 % 60, segundos % 60
    digitos = [hora // 10, hora % 10, minuto // 10, minuto % 10, segundo // 10, segundo % 10]
    return np.sum([notas[i, d] for i, d in enumerate(digitos)], axis=0)


def melhor_sequencia(notas: list[np.ndarray]) -> list[int]:
    """O conjunto de horários crescentes com a maior soma de notas.

    Carro branco embaixo do carimbo apaga um dígito, e 5 vira 8. Lido sozinho, aquele
    quadro erra. Aqui ele precisa cair entre o anterior e o seguinte, e o passo de cinco
    minutos, que é o ritmo da câmera, ganha um desempate pequeno. A imagem continua
    mandando: o desempate vale menos que um dígito legível.
    """
    acumulado = notas[0]
    origens: list[np.ndarray] = []
    for nota in notas[1:]:
        # Estritamente antes: o horário t só pode vir de t - 1 para trás.
        melhor_ate = np.maximum.accumulate(acumulado)
        onde = np.maximum.accumulate(np.where(acumulado == melhor_ate, np.arange(DIA), 0))
        vindo = np.concatenate([[-np.inf], melhor_ate[:-1]])
        origem = np.concatenate([[0], onde[:-1]])
        for passo in PASSOS_DA_CAMERA:
            no_ritmo = np.full(DIA, -np.inf)
            no_ritmo[passo:] = acumulado[:-passo] + DESEMPATE
            troca = no_ritmo > vindo
            vindo = np.where(troca, no_ritmo, vindo)
            origem = np.where(troca, np.arange(DIA) - passo, origem)
        acumulado = nota + vindo
        origens.append(origem)
    atual = int(np.argmax(acumulado))
    sequencia = [atual]
    for origem in reversed(origens):
        atual = int(origem[atual])
        sequencia.append(atual)
    return sequencia[::-1]


def ler_video(caminho: Path, dia: str) -> list[datetime]:
    captura = cv2.VideoCapture(str(caminho))
    notas = []
    try:
        while True:
            lido, quadro = captura.read()
            if not lido:
                break
            faixa = cv2.cvtColor(quadro[-ALTURA_FAIXA:], cv2.COLOR_BGR2GRAY)
            notas.append(notas_dos_segundos(notas_dos_digitos(faixa)))
    finally:
        captura.release()
    if not notas:
        return []
    meia_noite = datetime.fromisoformat(dia)
    return [meia_noite + timedelta(seconds=s) for s in melhor_sequencia(notas)]


def conferir(horarios: list[datetime], patio: dict) -> list[str]:
    """Os motivos para não confiar na leitura. Lista vazia quer dizer que bateu."""
    problemas = []
    if len(horarios) != patio["quadros_no_video"]:
        problemas.append(f"{len(horarios)} quadros, esperados {patio['quadros_no_video']}")
    for nome, lido in (("primeira_foto", horarios[:1]), ("ultima_foto", horarios[-1:])):
        esperado = patio[nome].replace("_", " ")
        if [h.strftime(FORMATO) for h in lido] != [esperado]:
            problemas.append(f"{nome} diferente de {esperado}")
    fora = sum(1 for a, b in zip(horarios, horarios[1:], strict=False) if b <= a)
    if fora:
        problemas.append(f"{fora} horários fora de ordem")
    fora_do_ritmo = 0
    for a, b in zip(horarios, horarios[1:], strict=False):
        resto = (b - a).total_seconds() % RITMO
        fora_do_ritmo += FOLGA < resto < RITMO - FOLGA
    if fora_do_ritmo:
        problemas.append(f"{fora_do_ritmo} intervalos que não são múltiplos de cinco minutos")
    return problemas


def carimbar(banco: Path, horarios: list[datetime]) -> int:
    """Troca a hora em que o programa rodou pela hora da foto, e refaz o CSV."""
    with Registro(banco) as registro:
        (camera,) = registro.cameras()
        antigos = registro.instantes(camera)
        if len(antigos) != len(horarios):
            raise ValueError(f"{banco.name}: {len(antigos)} leituras, {len(horarios)} fotos")
        novos = [h.isoformat() for h in horarios]
        if antigos != novos:
            registro.conexao.executemany(
                "UPDATE leitura SET instante = ? WHERE camera = ? AND instante = ?",
                [(novo, camera, antigo) for antigo, novo in zip(antigos, novos, strict=True)],
            )
            registro.conexao.commit()
        return registro.exportar_csv(banco.with_suffix(".csv"), camera)


def main() -> int:
    patios = json.loads((DEMO / "relatorio.json").read_text(encoding="utf-8"))["patios"]
    for apelido, patio in patios.items():
        horarios = ler_video(DEMO / "patios" / f"{apelido}.mp4", patio["dia"])
        problemas = conferir(horarios, patio)
        if problemas:
            print(f"{apelido}: {'; '.join(problemas)}", file=sys.stderr)
            return 1
        print(f"{apelido}: {len(horarios)} horários, de {horarios[0]} a {horarios[-1]}")
        for sufixo in ("", "_treinado"):
            banco = HISTORICO / f"{apelido}{sufixo}.db"
            if banco.exists():
                print(f"  {banco.name}: {carimbar(banco, horarios)} leituras com a hora da foto")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
