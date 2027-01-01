"""Painel do Baliza.

    streamlit run painel/app.py

Mostra o pátio com as vagas pintadas, o total de livres por setor e a curva
de ocupação do dia. Ele só chama o núcleo: nenhuma regra de decisão mora
aqui dentro.
"""

from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

import altair as alt  # noqa: E402
import cv2  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from baliza.captura import abrir_fonte  # noqa: E402
from baliza.desenho import anotar, legenda  # noqa: E402
from baliza.deteccao import abrir_detector  # noqa: E402
from baliza.envio import EXTENSOES, arquivo_temporario  # noqa: E402
from baliza.indicadores import calcular  # noqa: E402
from baliza.mapa import Mapa  # noqa: E402
from baliza.registro import Registro  # noqa: E402
from baliza.sistema import Baliza  # noqa: E402

DEMO = RAIZ / "demo"
# Pesos treinados de reserva, para mapa antigo que ainda não guarda os seus.
PESOS_TREINADOS = RAIZ / "modelos" / "vagas.pt"

st.set_page_config(page_title="Baliza", page_icon="P", layout="wide")


@st.cache_resource(show_spinner=False)
def carregar_sistema(caminho_mapa: str, modo: str, pesos: str | None,
                     tamanho: int, limiar: float, janelas: str) -> Baliza:
    grade = None
    if janelas != "quadro inteiro":
        colunas, linhas = janelas.split("x")
        grade = (int(colunas), int(linhas))
    mapa = Mapa.carregar(caminho_mapa)
    detector = abrir_detector(modo, pesos, tamanho=tamanho, janelas=grade)
    return Baliza(mapa, detector, limiar=limiar)


def _historico_do_modo(apelido: str, modo: str) -> Path | None:
    """O banco gravado por aquele detector naquela câmera, se existir.

    `demo/relatorio.json` guarda, para cada vídeo anotado, com que detector ele
    foi gerado. Sem essa consulta o painel escolhia pelo nome do arquivo e
    acertava por sorte em duas câmeras e errava na terceira.
    """
    relatorio = DEMO / "relatorio.json"
    if not relatorio.exists():
        return None
    try:
        anotado = json.loads(relatorio.read_text(encoding="utf-8")).get("anotado", {})
    except (json.JSONDecodeError, OSError):
        return None
    for chave, dados in anotado.items():
        if not (chave == apelido or chave.startswith(apelido + "_")):
            continue
        if dados.get("detector") != modo:
            continue
        banco = DEMO / "historico" / f"{chave}.db"
        if banco.exists():
            return banco
    return None


def cartoes(resultado, mapa) -> None:
    colunas = st.columns(3 + len(mapa.setores))
    colunas[0].metric("Vagas livres", resultado.livres)
    colunas[1].metric("Ocupadas", resultado.ocupadas)
    colunas[2].metric("Sem leitura", resultado.sem_leitura)
    for coluna, (setor, (livres, total)) in zip(
        colunas[3:], resultado.por_setor(mapa.por_id).items(), strict=False
    ):
        coluna.metric(f"Setor {setor}", f"{livres}/{total}")


def uso(series, instantes) -> None:
    """Os quatro números que respondem a quem cuida do pátio."""
    resumo = calcular(series, instantes)
    colunas = st.columns(4)
    colunas[0].metric("Ocupação média", f"{resumo.ocupacao_media:.0%}")
    colunas[1].metric(
        f"Pico, às {resumo.pico_instante:%H:%M}", f"{resumo.pico_ocupadas} de {resumo.vagas}"
    )
    colunas[2].metric("Veículos por vaga", f"{resumo.rotatividade:.2f}".replace(".", ","))
    if resumo.permanencia_mediana is None:
        mediana = "indefinida"
    else:
        horas, minutos = divmod(round(resumo.permanencia_mediana), 60)
        mediana = f"{horas} h {minutos:02d}"
    colunas[3].metric(
        "Permanência mediana", mediana,
        help="Metade dos carros ficou menos que isto. Fica indefinida quando menos da metade"
             " saiu durante a gravação.",
    )


def curva(banco: Path, camera: str, *, hora_da_foto: bool) -> None:
    """Desenha a ocupação do histórico.

    `hora_da_foto` diz se o carimbo das leituras é a hora em que a câmera fotografou. Num
    vídeo processado agora ele é a hora do processamento, que leva um minuto; usá-la no
    eixo daria a entender que o pátio encheu em um minuto. Nesse caso vale a ordem.
    """
    if not banco.exists():
        return
    with Registro(banco) as registro:
        serie = registro.serie_ocupacao(camera)
        series = registro.series(camera)
    if not serie:
        return
    tabela = pd.DataFrame(serie, columns=["instante", "ocupadas", "total"])
    tabela["ocupacao (%)"] = (tabela["ocupadas"] / tabela["total"] * 100).round(1)
    st.subheader("Ocupação ao longo do dia" if hora_da_foto else "Ocupação ao longo do vídeo")
    if hora_da_foto:
        tabela["instante"] = pd.to_datetime(tabela["instante"])
        uso(series, [i.to_pydatetime() for i in tabela["instante"]])
        eixo = alt.X("instante:T", title=None, axis=alt.Axis(format="%Hh", tickCount="hour"))
    else:
        tabela.insert(0, "leitura", range(1, len(tabela) + 1))
        eixo = alt.X("leitura:Q", title="leitura")
    st.altair_chart(
        alt.Chart(tabela, height=240)
        .mark_line(strokeWidth=2)
        .encode(x=eixo, y=alt.Y("ocupacao (%):Q", title="vagas ocupadas (%)")),
        use_container_width=True,
    )
    st.download_button(
        "Baixar histórico em CSV",
        tabela.to_csv(index=False).encode("utf-8"),
        file_name=f"ocupacao_{camera}.csv",
        mime="text/csv",
    )


st.title("Baliza")
st.caption("Ocupação de vagas de estacionamento a partir de câmera fixa")

mapas = sorted(DEMO.glob("mapas/*.json"))
if not mapas:
    st.error("Nenhum mapa de vagas em demo/mapas. Rode `python treino/montar_demo.py`.")
    st.stop()

with st.sidebar:
    st.header("Configuração")
    escolhido = st.selectbox("Câmera", mapas, format_func=lambda p: p.stem.upper())

    # A opção já abre no detector que funciona naquela câmera, medido e gravado
    # no mapa. Sem isso o painel abre no detector errado e mostra vaga ocupada
    # pintada de verde, que é a pior primeira impressão possível.
    mapa_escolhido = Mapa.carregar(escolhido)
    recomendado = mapa_escolhido.detector
    # E os PESOS têm que sair do mapa também, não de um caminho fixo: são dois
    # arquivos treinados, e cada câmera tem o seu. Com o caminho fixo, a PUCPR
    # rodava com o modelo errado e caia de 98,0% para 66,3% bem no slide que
    # resume o projeto.
    pesos_do_mapa = RAIZ / (mapa_escolhido.pesos or "") if mapa_escolhido.pesos else None
    pesos_treinados = pesos_do_mapa if pesos_do_mapa and pesos_do_mapa.exists() else PESOS_TREINADOS

    tem_treinado = pesos_treinados.exists()
    opcoes = ["veículos (YOLO11 do COCO, sem treino)"]
    if tem_treinado:
        opcoes.insert(0, "vagas (YOLO11 treinado no PKLot)")
    inicial = 0
    if recomendado == "veiculos" or not tem_treinado:
        inicial = len(opcoes) - 1
    escolha_modelo = st.radio("Detector", opcoes, index=inicial)
    modo = "vagas" if escolha_modelo.startswith("vagas") else "veiculos"
    pesos = str(pesos_treinados) if modo == "vagas" else str(RAIZ / "modelos" / "yolo11n.pt")
    if modo == "vagas":
        st.caption(f"Pesos: `{Path(pesos).name}`")
    if recomendado and modo != recomendado:
        st.caption(f"O medido para esta câmera é o detector **{recomendado}**.")

    tamanho = st.select_slider("Resolução de entrada", [640, 960, 1280, 1600], value=1280)
    janelas = st.selectbox(
        "Janelas deslizantes", ["quadro inteiro", "2x2", "3x2"],
        help="Recorta o quadro antes de detectar. Ajuda quando a câmera é distante.",
    )
    limiar = 0.30
    if modo == "veiculos":
        limiar = st.slider("Cobertura mínima da vaga", 0.05, 0.80, 0.30, 0.05)

    st.divider()
    origem = st.radio("Fonte", ["Vídeo de demonstração", "Enviar imagem", "Enviar vídeo"])
    quadros_max = st.number_input("Máximo de quadros", 1, 500, 40)

mapa = Mapa.carregar(escolhido)
st.write(
    f"**{mapa.camera}** · {len(mapa)} vagas · setores {', '.join(mapa.setores)}"
)

sistema = carregar_sistema(str(escolhido), modo, pesos, tamanho, limiar, janelas)
sistema.mapa = mapa

def processar(caminho: Path) -> None:
    painel_imagem = st.empty()
    painel_cartoes = st.empty()
    barra = st.progress(0.0)
    banco = DEMO / "historico" / f"{escolhido.stem}_painel.db"
    banco.parent.mkdir(parents=True, exist_ok=True)
    if banco.exists():
        banco.unlink()

    # O sistema fica guardado entre um clique e outro. Sem isto, o voto de maioria do
    # vídeo anterior decidiria os primeiros quadros deste.
    sistema.reiniciar()
    lidos = 0
    with Registro(banco) as registro, abrir_fonte(str(caminho)) as fonte:
        total = min(int(quadros_max), fonte.total_quadros or int(quadros_max))
        for _, quadro in fonte.quadros():
            resultado = sistema.processar(quadro)
            registro.gravar(mapa.camera, resultado)
            anotado = legenda(anotar(quadro, mapa, resultado))
            painel_imagem.image(
                cv2.cvtColor(anotado, cv2.COLOR_BGR2RGB), use_container_width=True
            )
            with painel_cartoes.container():
                cartoes(resultado, mapa)
            lidos += 1
            barra.progress(min(1.0, lidos / total))
            if lidos >= quadros_max:
                break

    barra.empty()
    st.success(f"{lidos} quadros processados.")
    curva(banco, mapa.camera, hora_da_foto=False)


alvo = None
if origem == "Vídeo de demonstração":
    video = DEMO / "patios" / f"{escolhido.stem}.mp4"
    if video.exists():
        alvo = nullcontext(video)
    else:
        st.warning("Vídeo de demonstração não encontrado.")
else:
    enviado = st.file_uploader("Arquivo", type=sorted(e.lstrip(".") for e in EXTENSOES))
    if enviado is not None:
        alvo = arquivo_temporario(enviado.name, enviado.getvalue())

if alvo is not None and st.button("Processar", type="primary"):
    try:
        with alvo as caminho:
            processar(caminho)
    except (OSError, ValueError) as erro:
        st.error(f"Não foi possível ler o arquivo: {erro}")
else:
    # A curva gravada precisa ter saído do MESMO detector que está marcado ao
    # lado. Abrir a PUCPR com "vagas" selecionado e mostrar a curva do detector
    # geral, que para no pico de 38 de 100, é a leitura errada mais fácil de
    # alguém fazer na sala, e ela deprecia justamente o que funciona.
    historico = _historico_do_modo(escolhido.stem, modo)
    if historico is not None:
        st.info(f"Mostrando o histórico da última execução gravada, "
                f"feita com o detector **{modo}**. Clique em Processar para "
                f"rodar agora.")
        curva(historico, mapa.camera, hora_da_foto=True)
    else:
        st.info("Clique em **Processar** para rodar este detector nesta câmera. "
                "Não há execução gravada com essa combinação.")
