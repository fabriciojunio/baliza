from datetime import datetime, timedelta

import pytest

from baliza.indicadores import (
    calcular,
    limpar,
    mediana_com_censura,
    ocupacao_por_hora,
    permanencias,
)
from baliza.tipos import Estado

LETRAS = {"o": Estado.OCUPADA, "-": Estado.LIVRE, "?": Estado.SEM_LEITURA}


def serie(texto):
    return [LETRAS[letra] for letra in texto]


def texto(valores):
    return "".join({True: "o", False: "-", None: "?"}[v] for v in valores)


@pytest.mark.parametrize(
    ("antes", "depois"),
    [
        ("---o---", "-------"),
        ("ooo-ooo", "ooooooo"),
        ("---oo---", "---oo---"),
        ("o------", "o------"),
        ("------o", "------o"),
        ("ooo?ooo", "ooooooo"),
        ("??--oo", "??--oo"),
        ("oo?---", "ooo---"),
        ("--o-o--", "-------"),
        ("", ""),
    ],
)
def test_limpar(antes, depois):
    assert texto(limpar(serie(antes))) == depois


def test_limpar_com_minimo_um_nao_absorve_nada():
    assert texto(limpar(serie("-o-o-"), minimo=1)) == "-o-o-"


def test_limpar_recusa_minimo_zero():
    with pytest.raises(ValueError, match="minimo"):
        limpar(serie("--"), minimo=0)


def test_limpar_nao_muda_a_quantidade_de_leituras():
    original = serie("o-o--oo-?-ooo-o?--")
    assert len(limpar(original, minimo=3)) == len(original)


def test_permanencia_inteira_dentro_do_video():
    (unica,) = permanencias("7", serie("--ooo--"))
    assert (unica.inicio, unica.leituras) == (2, 3)
    assert unica.chegada_vista and unica.saida_vista


def test_carro_que_ja_estava_nao_tem_chegada_vista():
    (unica,) = permanencias("7", serie("ooo---"))
    assert not unica.chegada_vista and unica.saida_vista


def test_carro_que_ficou_ate_o_fim_nao_tem_saida_vista():
    (unica,) = permanencias("7", serie("---ooo"))
    assert unica.chegada_vista and not unica.saida_vista


def test_ocupada_logo_depois_de_vaga_sem_leitura_nao_conta_como_chegada():
    (unica,) = permanencias("7", serie("??ooo--"))
    assert not unica.chegada_vista


def test_dois_carros_na_mesma_vaga():
    assert [p.leituras for p in permanencias("7", serie("-oo--ooo-"))] == [2, 3]


def test_mediana_sem_censura_e_a_mediana_comum():
    assert mediana_com_censura([1, 2, 3, 4, 5], [True] * 5) == 3


def test_mediana_usa_quem_ainda_esta_la():
    # Sem os dois que ficaram, a mediana seria 2. Eles estavam lá havia 9 leituras.
    assert mediana_com_censura([1, 2, 3, 9, 9], [True, True, True, False, False]) == 3


def test_mediana_desconhecida_quando_a_maioria_nao_saiu():
    assert mediana_com_censura([2, 9, 9, 9], [True, False, False, False]) is None


def test_mediana_de_ninguem():
    assert mediana_com_censura([], []) is None


def test_mediana_confere_exemplo_calculado_a_mao():
    # Tempos 6,6,6,7,10 com saída e 6,9,10,11 ainda lá:
    # S(6) = 1 - 3/9 = 0,667; S(7) = 0,667 * (1 - 1/5) = 0,533; S(10) = 0,533 * (1 - 1/3) = 0,356.
    duracoes = [6, 6, 6, 7, 10, 6, 9, 10, 11]
    saiu = [True, True, True, True, True, False, False, False, False]
    assert mediana_com_censura(duracoes, saiu) == 10


def test_mediana_recusa_listas_de_tamanhos_diferentes():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        mediana_com_censura([1, 2], [True])


def test_resumo_do_patio():
    resumo = calcular(
        {"1": serie("--oooo--"), "2": serie("oooooooo"), "3": serie("--------"), "4": serie("-oo--ooo")}
    )
    assert resumo.leituras == 8
    assert resumo.vagas == 4
    assert resumo.ocupacao_media == pytest.approx((4 + 8 + 0 + 5) / 32)
    assert (resumo.pico_ocupadas, resumo.pico_leitura) == (3, 2)
    assert resumo.chegadas == 3
    assert resumo.rotatividade == 1.0
    assert resumo.ja_estavam == 1
    assert resumo.ainda_estao == 2
    assert resumo.nunca_usadas == ("3",)
    assert resumo.sem_leitura == 0


def test_leitura_piscando_nao_cria_carro():
    resumo = calcular({"1": serie("oo-oo-oo-o"), "2": serie("----------")})
    assert resumo.rotatividade == 0.5
    assert resumo.chegadas == 0


def test_sem_leitura_sai_do_denominador_da_ocupacao():
    resumo = calcular({"1": serie("??oo"), "2": serie("oooo")})
    assert resumo.ocupacao_media == 1.0
    assert resumo.sem_leitura == pytest.approx(2 / 8)


def test_patio_inteiro_sem_leitura():
    resumo = calcular({"1": serie("????")})
    assert resumo.ocupacao_media == 0.0
    assert resumo.nunca_usadas == ("1",)


@pytest.mark.parametrize("series", [{}, {"1": []}])
def test_sem_leituras_e_erro(series):
    with pytest.raises(ValueError, match="não há leituras"):
        calcular(series)


def test_series_de_tamanhos_diferentes_sao_erro():
    with pytest.raises(ValueError, match="quantidades diferentes"):
        calcular({"1": serie("--"), "2": serie("---")})


def test_ocupacao_por_hora():
    horas = ocupacao_por_hora(
        {"1": serie("--oo"), "2": serie("oooo")},
        inicio=datetime(2013, 1, 17, 10, 0),
        intervalo=timedelta(minutes=30),
    )
    assert horas == {10: 0.5, 11: 1.0}


def test_ocupacao_por_hora_recusa_intervalo_zero():
    with pytest.raises(ValueError, match="positivo"):
        ocupacao_por_hora({"1": serie("--")}, datetime(2013, 1, 1), timedelta(0))
