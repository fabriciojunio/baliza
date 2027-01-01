"""Linha de comando do Baliza.

    baliza rodar demo/patios/ufpr04_dia.mp4 --mapa demo/mapas/ufpr04.json
    baliza rodar 0 --mapa meu_patio.json --mostrar
    baliza mapa-do-pklot dados/PKLot ... --saida demo/mapas/ufpr04.json
    baliza indicadores demo/historico/ufpr04.db
    baliza demonstracao
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
DEMO = RAIZ / "demo"
MODELOS = RAIZ / "modelos"


def _resolver_detector(escolhido: str | None, pesos: str | None, mapa) -> tuple[str, str, str]:
    """Decide qual detector usar, e explica a decisão.

    Quem passa --detector manda. Sem isso vale a recomendação gravada no mapa,
    que saiu de medição naquela câmera. Se o modelo treinado for o recomendado
    mas os pesos não estiverem em disco, cai no detector geral avisando, em vez
    de morrer com erro de arquivo.
    """
    if escolhido:
        modo, motivo = escolhido, "pedido na linha de comando"
    elif getattr(mapa, "detector", None):
        modo, motivo = mapa.detector, f"recomendado para a camera {mapa.camera}"
    else:
        modo, motivo = "veiculos", "padrao"

    if modo == "classico":
        sugeridos = getattr(mapa, "pesos", None) if not escolhido else None
        caminho = Path(pesos or sugeridos or RAIZ / "resultados" / "pdi_calibracao.json")
        if not caminho.is_absolute() and not caminho.exists():
            caminho = RAIZ / caminho
        return modo, str(caminho), motivo

    if modo == "vagas":
        sugeridos = getattr(mapa, "pesos", None) if not escolhido else None
        caminho = Path(pesos or sugeridos or MODELOS / "vagas.pt")
        if not caminho.is_absolute():
            caminho = RAIZ / caminho if not caminho.exists() else caminho
        if not caminho.exists():
            return ("veiculos", str(MODELOS / "yolo11n.pt"),
                    f"{caminho.name} nao esta em disco, usando o detector geral")
        return modo, str(caminho), motivo

    caminho = Path(pesos) if pesos else MODELOS / "yolo11n.pt"
    return modo, str(caminho), motivo


def _comando_rodar(args) -> int:
    from .captura import FonteIndisponivel, abrir_fonte
    from .deteccao import abrir_detector
    from .mapa import Mapa
    from .registro import Registro
    from .sistema import Baliza

    mapa = Mapa.carregar(args.mapa)
    modo, pesos, motivo = _resolver_detector(args.detector, args.pesos, mapa)
    try:
        detector = abrir_detector(
            modo=modo,
            pesos=pesos,
            confianca=args.confianca,
            tamanho=args.tamanho,
            dispositivo=args.dispositivo,
            janelas=args.janelas,
        )
    except (OSError, ValueError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2
    # O CSV sai do histórico. Sem banco pedido, o histórico mora na memória.
    registro = Registro(args.banco or ":memory:") if args.banco or args.csv else None
    sistema = Baliza(mapa, detector, limiar=args.limiar, janela_suavizacao=args.janela,
                     registro=registro)

    try:
        fonte = abrir_fonte(args.alvo, intervalo_s=args.intervalo, limite=args.limite)
    except FonteIndisponivel as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2

    # O nome do arquivo de pesos entra na linha de proposito: sao dois modelos
    # treinados, "vagas" e ao mesmo tempo o nome do modo e de um dos arquivos, e
    # sem isso nao da para saber na aula qual dos dois esta rodando.
    detalhe = f", pesos {Path(pesos).name}" if modo == "vagas" else ""
    print(f"camera {mapa.camera}, {len(mapa)} vagas, detector {modo}{detalhe}"
          f" ({motivo}) em {detector.dispositivo}")
    if args.mostrar:
        print("espaco pausa, q encerra")

    resultados = sistema.rodar(fonte, mostrar=args.mostrar, gravar=args.gravar)
    if not resultados:
        print("nenhum quadro lido", file=sys.stderr)
        return 1

    ultimo = resultados[-1]
    media_ms = sum(r.ms_inferencia for r in resultados) / len(resultados)
    print(f"\n{len(resultados)} quadros processados, {media_ms:.0f} ms por quadro em media")
    print(f"ultimo estado: {ultimo.livres} livres, {ultimo.ocupadas} ocupadas,"
          f" {ultimo.sem_leitura} sem leitura")
    for setor, (livres, total) in ultimo.por_setor(mapa.por_id).items():
        print(f"  setor {setor}: {livres} livres de {total}")

    if registro is not None:
        if args.csv:
            linhas = registro.exportar_csv(args.csv, mapa.camera)
            print(f"{linhas} leituras exportadas para {args.csv}")
        registro.fechar()
    return 0


def _comando_mapa_pklot(args) -> int:
    from . import pklot
    from .mapa import dividir_em_setores

    try:
        fotos = pklot.listar_fotos(
            args.raiz, estacionamentos=(args.estacionamento,), limite_por_dia=1
        )
    except FileNotFoundError as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2
    if not fotos:
        print(f"erro: nenhuma foto de {args.estacionamento} em {args.raiz}", file=sys.stderr)
        return 2
    foto = fotos[0]
    mapa = pklot.mapa_de_anotacao(foto.anotacao, args.estacionamento, 1280, 720)
    mapa = dividir_em_setores(mapa, args.setores)
    mapa.salvar(args.saida)
    print(f"{len(mapa)} vagas, setores {', '.join(mapa.setores)} -> {args.saida}")
    return 0


def _comando_demonstracao(args) -> int:
    """Roda o pacote de demonstração que acompanha o repositório."""
    from .captura import abrir_fonte
    from .deteccao import abrir_detector
    from .mapa import Mapa
    from .sistema import Baliza

    pasta = Path(args.pasta) if args.pasta else DEMO
    mapas = sorted((pasta / "mapas").glob("*.json"))
    if not mapas:
        print(f"erro: nenhum mapa em {pasta / 'mapas'}", file=sys.stderr)
        return 2

    print("Demonstracao do Baliza\n")
    for indice, caminho in enumerate(mapas, 1):
        print(f"  {indice}. {caminho.stem}")
    escolha = args.escolha
    if escolha is None:
        try:
            escolha = int(input("\nqual? ") or "1")
        except (ValueError, EOFError):
            escolha = 1
    caminho_mapa = mapas[max(1, min(escolha, len(mapas))) - 1]

    mapa = Mapa.carregar(caminho_mapa)
    video = pasta / "patios" / f"{caminho_mapa.stem}.mp4"
    alvo = str(video) if video.exists() else str(pasta / "patios" / caminho_mapa.stem)

    modo, pesos, motivo = _resolver_detector(args.detector, args.pesos, mapa)
    detalhe = f", pesos {Path(pesos).name}" if modo == "vagas" else ""
    print(f"detector {modo}{detalhe} ({motivo})")
    try:
        detector = abrir_detector(modo, pesos, tamanho=args.tamanho)
    except (OSError, ValueError) as erro:
        print(f"erro: {erro}", file=sys.stderr)
        return 2
    sistema = Baliza(mapa, detector)
    resultados = sistema.rodar(abrir_fonte(alvo), mostrar=not args.sem_janela)
    if resultados:
        ultimo = resultados[-1]
        print(f"\n{ultimo.livres} vagas livres de {ultimo.total}")
    return 0


def _tempo(minutos: float | None) -> str:
    if minutos is None:
        return "não dá para saber, porque menos da metade saiu durante a gravação"
    horas, resto = divmod(round(minutos), 60)
    return f"{horas} h {resto:02d} min" if horas else f"{resto} min"


def _comando_indicadores(args) -> int:
    """Lê um histórico gravado e diz como o pátio foi usado."""
    from .indicadores import calcular, ocupacao_por_hora
    from .registro import Registro

    if not Path(args.banco).is_file():
        print(f"erro: histórico não encontrado: {args.banco}", file=sys.stderr)
        return 2
    with Registro(args.banco) as registro:
        cameras = registro.cameras()
        camera = args.camera or (cameras[0] if len(cameras) == 1 else None)
        if camera not in cameras:
            print(f"erro: escolha a câmera com --camera: {', '.join(cameras)}", file=sys.stderr)
            return 2
        series = registro.series(camera)
        instantes = [datetime.fromisoformat(i) for i in registro.instantes(camera)]

    resumo = calcular(series, instantes, minimo=args.minimo)
    print(f"câmera {camera}, {resumo.vagas} vagas, {resumo.leituras} leituras")
    print(f"período: {instantes[0]:%d/%m/%Y %H:%M} a {instantes[-1]:%d/%m/%Y %H:%M}")
    print(f"ocupação média: {resumo.ocupacao_media:.1%}")
    print(
        f"pico: {resumo.pico_ocupadas} de {resumo.vagas} vagas,"
        f" às {resumo.pico_instante:%H:%M}"
    )
    print(f"veículos por vaga: {resumo.rotatividade:.2f}")
    print(f"permanência mediana: {_tempo(resumo.permanencia_mediana)}")
    print(
        f"chegadas vistas: {resumo.chegadas}; já estavam: {resumo.ja_estavam};"
        f" ainda estavam no fim: {resumo.ainda_estao}"
    )
    print(f"vagas que ninguém usou: {len(resumo.nunca_usadas)}")
    if resumo.sem_leitura:
        print(f"leituras sem resposta do detector: {resumo.sem_leitura:.1%}")
    print("\nocupação por hora")
    for hora, fracao in ocupacao_por_hora(series, instantes, minimo=args.minimo).items():
        print(f"  {hora:02d}h  {fracao:6.1%}  {'#' * round(fracao * 40)}")
    return 0


def _grade(texto: str) -> tuple[int, int]:
    try:
        colunas, linhas = texto.lower().split("x")
        return int(colunas), int(linhas)
    except ValueError as erro:
        raise argparse.ArgumentTypeError(f"grade invalida: {texto} (use 3x2)") from erro


def construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baliza",
        description="Ocupacao de vagas de estacionamento a partir de camera fixa",
    )
    sub = parser.add_subparsers(dest="comando")

    rodar = sub.add_parser("rodar", help="processa video, pasta de fotos, imagem ou camera")
    rodar.add_argument("alvo", help="arquivo, pasta, indice de camera ou URL rtsp")
    rodar.add_argument("--mapa", required=True, help="JSON com o mapa de vagas")
    rodar.add_argument("--detector", choices=("veiculos", "vagas", "classico"), default=None,
                       help="sem isso vale a recomendacao gravada no mapa")
    rodar.add_argument("--pesos", default=None, help="pesos do YOLO ou JSON de calibracao do classico")
    rodar.add_argument("--tamanho", type=int, default=1280, help="lado da entrada do modelo")
    rodar.add_argument("--confianca", type=float, default=0.25)
    rodar.add_argument("--limiar", type=float, default=0.30,
                       help="fracao da vaga coberta para chama-la de ocupada")
    rodar.add_argument("--janela", type=int, default=5, help="quadros do voto de maioria")
    rodar.add_argument("--intervalo", type=float, default=0.0,
                       help="segundos entre leituras, 0 le todo quadro")
    rodar.add_argument("--limite", type=int, default=None, help="maximo de quadros")
    rodar.add_argument("--mostrar", action="store_true", help="abre a janela")
    rodar.add_argument("--gravar", default=None, help="salva o video anotado")
    rodar.add_argument("--banco", default=None, help="arquivo SQLite do historico")
    rodar.add_argument("--csv", default=None, help="exporta o historico ao final")
    rodar.add_argument("--dispositivo", default="auto", help="auto, cpu ou cuda:0")
    rodar.add_argument("--janelas", default=None, type=_grade,
                       help="grade de janelas deslizantes, por exemplo 3x2")
    rodar.set_defaults(funcao=_comando_rodar)

    mapa = sub.add_parser("mapa-do-pklot", help="gera o mapa de vagas a partir do XML do PKLot")
    mapa.add_argument("raiz", help="pasta onde o PKLot foi extraido")
    mapa.add_argument("--estacionamento", default="UFPR04", help="UFPR04, UFPR05 ou PUCPR")
    mapa.add_argument("--setores", type=int, default=3)
    mapa.add_argument("--saida", required=True)
    mapa.set_defaults(funcao=_comando_mapa_pklot)

    resumo = sub.add_parser("indicadores", help="resume o uso do pátio a partir do histórico")
    resumo.add_argument("banco", help="arquivo SQLite gravado com --banco")
    resumo.add_argument("--camera", default=None, help="obrigatória se o banco tiver mais de uma")
    resumo.add_argument("--minimo", type=int, choices=range(1, 61), metavar="1-60", default=2,
                        help="trecho mais curto que isto é tratado como erro de leitura")
    resumo.set_defaults(funcao=_comando_indicadores)

    demo = sub.add_parser("demonstracao", help="roda o pacote de demonstracao")
    demo.add_argument("--pasta", default=None)
    demo.add_argument("--escolha", type=int, default=None)
    demo.add_argument("--pesos", default=None)
    demo.add_argument("--detector", choices=("veiculos", "vagas", "classico"), default=None)
    demo.add_argument("--tamanho", type=int, default=1280)
    demo.add_argument("--sem-janela", action="store_true")
    demo.set_defaults(funcao=_comando_demonstracao)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = construir_parser()
    # None significa "le a linha de comando de verdade", e lista vazia
    # significa "não veio argumento nenhum". Tratar os dois como a mesma coisa
    # fazia o programa ignorar tudo o que o usuário digitou.
    if argv is None:
        argv = sys.argv[1:]
    # Sem argumento nenhum o programa cai na demonstração, que e o que quem
    # abriu por engano quer ver. Com argumento errado, o argparse reclama.
    args = parser.parse_args(argv or ["demonstracao"])
    return args.funcao(args)


if __name__ == "__main__":  # pragma: sem cobertura
    raise SystemExit(main())
