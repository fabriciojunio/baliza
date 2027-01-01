"""Do histórico de leituras aos números que interessam a quem cuida do pátio.

O detector responde "esta vaga está ocupada agora?". Quem administra pergunta outra
coisa: quanto tempo o carro fica, quantos carros passam por vaga, a que horas enche.
Este módulo faz essa passagem.

Dois cuidados mudam o resultado:

- Leitura trocada por um quadro só vira um "carro" que nunca existiu e infla a
  rotatividade. Trecho mais curto que `minimo` é absorvido pelo vizinho.
- O carro que já estava na vaga quando o vídeo começou, ou que ainda está quando ele
  termina, tem permanência desconhecida. Jogar esses casos fora encurta a mediana,
  porque são justamente os que ficam muito. Os que ainda estão lá entram como "ficou
  pelo menos isto" (estimador de Kaplan e Meier); os que já estavam ficam de fora, e a
  quantidade aparece no resultado.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime

from .tipos import Estado

Serie = Sequence[Estado]


@dataclass(frozen=True)
class Permanencia:
    """Um trecho contínuo de ocupação de uma vaga.

    `minutos` vai da leitura em que o carro apareceu até a leitura em que a vaga foi
    vista livre. Como ninguém olhou entre uma leitura e outra, o erro é de até um
    intervalo em cada ponta. Sem saída vista, conta até a última leitura.
    """

    vaga_id: str
    inicio: int
    leituras: int
    minutos: float
    chegada_vista: bool
    saida_vista: bool


@dataclass(frozen=True)
class Indicadores:
    leituras: int
    vagas: int
    ocupacao_media: float
    pico_ocupadas: int
    pico_instante: datetime
    chegadas: int
    rotatividade: float
    permanencia_mediana: float | None  # em minutos
    ja_estavam: int
    ainda_estao: int
    nunca_usadas: tuple[str, ...]
    sem_leitura: float


def _preencher(serie: Serie) -> list[bool | None]:
    """Vaga sem leitura repete o último estado conhecido; antes dele, não há estado."""
    saida: list[bool | None] = []
    ultimo: bool | None = None
    for estado in serie:
        if estado is not Estado.SEM_LEITURA:
            ultimo = estado is Estado.OCUPADA
        saida.append(ultimo)
    return saida


def _trechos(valores: Sequence[bool | None]) -> list[tuple[bool | None, int]]:
    trechos: list[tuple[bool | None, int]] = []
    for valor in valores:
        if trechos and trechos[-1][0] == valor:
            trechos[-1] = (valor, trechos[-1][1] + 1)
        else:
            trechos.append((valor, 1))
    return trechos


def limpar(serie: Serie, minimo: int = 2) -> list[bool | None]:
    """Absorve trechos mais curtos que `minimo` que estejam entre dois iguais.

    A ponta do vídeo não é mexida: lá não dá para saber se o trecho é curto ou se foi
    a gravação que acabou.
    """
    if minimo < 1:
        raise ValueError("minimo precisa ser pelo menos 1")
    trechos = _trechos(_preencher(serie))
    mudou = True
    while mudou:
        mudou = False
        for i in range(1, len(trechos) - 1):
            antes, atual, depois = trechos[i - 1], trechos[i], trechos[i + 1]
            if atual[1] < minimo and antes[0] is not None and antes[0] == depois[0]:
                trechos[i - 1 : i + 2] = [(antes[0], antes[1] + atual[1] + depois[1])]
                mudou = True
                break
    return [valor for valor, tamanho in trechos for _ in range(tamanho)]


def permanencias(
    vaga_id: str, serie: Serie, instantes: Sequence[datetime], minimo: int = 2
) -> list[Permanencia]:
    """Cada passagem de veículo por uma vaga, na ordem em que aconteceu."""
    if len(serie) != len(instantes):
        raise ValueError("serie e instantes precisam ter o mesmo tamanho")
    saida = []
    posicao = 0
    trechos = _trechos(limpar(serie, minimo))
    for i, (ocupada, tamanho) in enumerate(trechos):
        if ocupada:
            fim = min(posicao + tamanho, len(instantes) - 1)
            saida.append(
                Permanencia(
                    vaga_id=vaga_id,
                    inicio=posicao,
                    leituras=tamanho,
                    minutos=(instantes[fim] - instantes[posicao]).total_seconds() / 60,
                    # Antes dele precisa haver uma vaga vista livre, e não o começo do
                    # vídeo nem uma vaga que ninguém conseguiu ler.
                    chegada_vista=i > 0 and trechos[i - 1][0] is False,
                    saida_vista=i < len(trechos) - 1,
                )
            )
        posicao += tamanho
    return saida


def mediana_com_censura(duracoes: Sequence[float], saiu: Sequence[bool]) -> float | None:
    """Mediana de Kaplan e Meier. None quando menos da metade saiu durante o vídeo."""
    if len(duracoes) != len(saiu):
        raise ValueError("duracoes e saiu precisam ter o mesmo tamanho")
    sobrevivencia = 1.0
    for tempo in sorted({d for d, s in zip(duracoes, saiu, strict=True) if s}):
        em_risco = sum(1 for d in duracoes if d >= tempo)
        saidas = sum(1 for d, s in zip(duracoes, saiu, strict=True) if s and d == tempo)
        sobrevivencia *= 1 - saidas / em_risco
        # A conta é com números quebrados, e 0,5 raramente sai exato.
        if sobrevivencia <= 0.5 + 1e-12:
            return float(tempo)
    return None


def calcular(
    series: Mapping[str, Serie], instantes: Sequence[datetime], minimo: int = 2
) -> Indicadores:
    """Resume o uso do pátio no período gravado."""
    total = len(instantes)
    if not series or not total:
        raise ValueError("não há leituras para resumir")
    if any(len(serie) != total for serie in series.values()):
        raise ValueError("cada vaga precisa ter o mesmo tamanho que instantes")

    limpas = {vaga: limpar(serie, minimo) for vaga, serie in series.items()}
    por_leitura = [sum(1 for s in limpas.values() if s[i]) for i in range(total)]
    conhecidas = sum(1 for s in limpas.values() for valor in s if valor is not None)
    todas = [
        p
        for vaga, serie in series.items()
        for p in permanencias(vaga, serie, instantes, minimo)
    ]
    chegadas = [p for p in todas if p.chegada_vista]
    usadas = {p.vaga_id for p in todas}
    pico = max(por_leitura)

    return Indicadores(
        leituras=total,
        vagas=len(series),
        ocupacao_media=sum(por_leitura) / conhecidas if conhecidas else 0.0,
        pico_ocupadas=pico,
        pico_instante=instantes[por_leitura.index(pico)],
        chegadas=len(chegadas),
        rotatividade=len(todas) / len(series),
        permanencia_mediana=mediana_com_censura(
            [p.minutos for p in chegadas], [p.saida_vista for p in chegadas]
        ),
        ja_estavam=sum(1 for p in todas if not p.chegada_vista),
        ainda_estao=sum(1 for p in todas if not p.saida_vista),
        nunca_usadas=tuple(vaga for vaga in series if vaga not in usadas),
        sem_leitura=sum(1 for s in series.values() for e in s if e is Estado.SEM_LEITURA)
        / (total * len(series)),
    )


def ocupacao_por_hora(
    series: Mapping[str, Serie], instantes: Sequence[datetime], minimo: int = 2
) -> dict[int, float]:
    """Hora do dia -> fração média de vagas ocupadas nas leituras daquela hora."""
    ocupadas: dict[int, int] = {}
    lidas: dict[int, int] = {}
    for serie in series.values():
        for instante, valor in zip(instantes, limpar(serie, minimo), strict=True):
            if valor is None:
                continue
            lidas[instante.hour] = lidas.get(instante.hour, 0) + 1
            ocupadas[instante.hour] = ocupadas.get(instante.hour, 0) + int(valor)
    return {hora: ocupadas[hora] / lidas[hora] for hora in sorted(lidas)}
