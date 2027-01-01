"""Calcula os indicadores dos quatro históricos e desenha a comparação da PUCPR.

    python treino/indicadores_da_demo.py

Não usa a base nem o modelo: parte dos bancos que já estão em `demo/historico/`. Um
teste roda este arquivo e compara com o que está publicado, então o gráfico e a tabela
de `docs/INDICADORES.md` não envelhecem calados.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from baliza.indicadores import calcular, ocupacao_por_hora  # noqa: E402
from baliza.registro import Registro  # noqa: E402

HISTORICO = RAIZ / "demo" / "historico"
SAIDA_JSON = RAIZ / "resultados" / "indicadores.json"
SAIDA_SVG = RAIZ / "docs" / "figuras" / "indicadores-pucpr.svg"
BANCOS = ("ufpr04", "ufpr05", "pucpr", "pucpr_treinado")

LARGURA, ALTURA = 760, 400
X0, X1, Y0, Y1 = 62, 560, 86, 340


def medir(nome: str) -> dict:
    with Registro(HISTORICO / f"{nome}.db") as registro:
        (camera,) = registro.cameras()
        series = registro.series(camera)
        instantes = [datetime.fromisoformat(i) for i in registro.instantes(camera)]
    resumo = asdict(calcular(series, instantes))
    resumo["pico_instante"] = resumo["pico_instante"].isoformat()
    for campo in ("ocupacao_media", "rotatividade", "sem_leitura"):
        resumo[campo] = round(resumo[campo], 4)
    if resumo["permanencia_mediana"] is not None:
        resumo["permanencia_mediana"] = round(resumo["permanencia_mediana"], 1)
    horas = ocupacao_por_hora(series, instantes)
    return {
        "camera": camera,
        **resumo,
        "por_hora": {str(hora): round(fracao, 4) for hora, fracao in horas.items()},
    }


def _linha(valores: dict[str, float], cor: str, rotulo: str, detalhe: str) -> str:
    horas = [int(h) for h in valores]
    passo = (X1 - X0) / (horas[-1] - horas[0])
    pontos = [
        (X0 + (int(h) - horas[0]) * passo, Y1 - fracao * (Y1 - Y0))
        for h, fracao in valores.items()
    ]
    caminho = " ".join(f"{x:.1f},{y:.1f}" for x, y in pontos)
    marcas = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{cor}" stroke="#fff" stroke-width="2">'
        f"<title>{h}h: {fracao:.0%}</title></circle>"
        for (x, y), (h, fracao) in zip(pontos, valores.items(), strict=True)
    )
    x, y = pontos[-1]
    return (
        f'<polyline points="{caminho}" fill="none" stroke="{cor}" stroke-width="2"/>{marcas}'
        f'<text x="{x + 14:.1f}" y="{y + 1:.1f}" class="nome">{rotulo}</text>'
        f'<text x="{x + 14:.1f}" y="{y + 18:.1f}" class="eixo">{detalhe}</text>'
    )


def desenhar(geral: dict, treinado: dict) -> str:
    grade = "".join(
        f'<line x1="{X0}" x2="{X1}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e5e7eb"/>'
        f'<text x="{X0 - 10}" y="{y + 4:.1f}" class="eixo" text-anchor="end">{fracao}%</text>'
        for fracao in (0, 25, 50, 75, 100)
        for y in [Y1 - fracao / 100 * (Y1 - Y0)]
    )
    horas = [int(h) for h in treinado["por_hora"]]
    passo = (X1 - X0) / (horas[-1] - horas[0])
    eixo = "".join(
        f'<text x="{X0 + (h - horas[0]) * passo:.1f}" y="{Y1 + 22}" class="eixo"'
        f' text-anchor="middle">{h}h</text>'
        for h in horas
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LARGURA} {ALTURA}"'
        ' role="img" aria-labelledby="titulo descricao">'
        '<title id="titulo">Vagas ocupadas na PUCPR em 29/10/2012, por hora</title>'
        '<desc id="descricao">O detector treinado mostra o pátio cheio de manhã, mais vazio no'
        " almoço e cheio à noite. O detector geral mostra o pátio quase vazio o dia inteiro.</desc>"
        "<style>text{font-family:system-ui,-apple-system,'Segoe UI',sans-serif;fill:#1f2937}"
        ".titulo{font-size:17px;font-weight:600}.eixo{font-size:12px;fill:#4b5563}"
        ".nome{font-size:13px;font-weight:600}</style>"
        f'<rect width="{LARGURA}" height="{ALTURA}" fill="#ffffff"/>'
        f'<text x="{X0 - 40}" y="32" class="titulo">O mesmo pátio, o mesmo dia, dois detectores</text>'
        f'<text x="{X0 - 40}" y="54" class="eixo">Vagas ocupadas na PUCPR em 29/10/2012,'
        " média de cada hora</text>"
        f"{grade}{eixo}"
        f"{_linha(treinado['por_hora'], '#1971c2', 'Treinado no PKLot', 'acerta 98,0% das vagas')}"
        f"{_linha(geral['por_hora'], '#e8590c', 'Geral, sem treino', 'acerta 43,5% das vagas')}"
        "</svg>\n"
    )


def main() -> int:
    medidas = {nome: medir(nome) for nome in BANCOS}
    SAIDA_JSON.write_text(
        json.dumps(medidas, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    SAIDA_SVG.write_text(
        desenhar(medidas["pucpr"], medidas["pucpr_treinado"]), encoding="utf-8", newline="\n"
    )
    print(f"{SAIDA_JSON.relative_to(RAIZ)}\n{SAIDA_SVG.relative_to(RAIZ)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
