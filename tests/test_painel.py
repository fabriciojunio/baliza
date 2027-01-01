"""O painel abre, troca de pátio e mostra o histórico, sem carregar modelo nenhum."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

PAINEL = Path(__file__).resolve().parents[1] / "painel" / "app.py"


@pytest.fixture
def painel():
    app = AppTest.from_file(str(PAINEL), default_timeout=60)
    app.run()
    return app


def numeros(app):
    return {m.label: m.value for m in app.metric}


def test_abre_sem_erro_e_mostra_o_uso_do_patio(painel):
    assert not painel.exception
    assert set(numeros(painel)) == {
        "Ocupação média",
        "Pico, às 18:53",
        "Veículos por vaga",
        "Permanência mediana",
    }


@pytest.mark.parametrize(
    ("patio", "media", "mediana"),
    [("ufpr04", "36%", "2 h 05"), ("ufpr05", "84%", "indefinida"), ("pucpr", "68%", "4 h 35")],
)
def test_cada_patio_mostra_os_seus_numeros(painel, patio, media, mediana):
    escolha = painel.sidebar.selectbox[0]
    (opcao,) = [o for o in escolha.options if patio in o.lower()]
    escolha.select(opcao).run()
    assert not painel.exception
    assert numeros(painel)["Ocupação média"] == media
    assert numeros(painel)["Permanência mediana"] == mediana
