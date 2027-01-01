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


def horas(quantidade, passo=5):
    return [datetime(2013, 1, 17, 10, 0) + timedelta(minutes=passo * i) for i in range(quantidade)]


def ficou(texto_da_serie):
    return permanencias("7", serie(texto_da_serie), horas(len(texto_da_serie)))


def resumir(**textos):
    series = {vaga.lstrip("v"): serie(t) for vaga, t in textos.items()}
    return calcular(series, horas(max(len(t) for t in textos.values())))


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
    (unica,) = ficou("--ooo--")
    assert (unica.inicio, unica.leituras, unica.minutos) == (2, 3, 15)
    assert unica.chegada_vista and unica.saida_vista


def test_carro_que_ja_estava_nao_tem_chegada_vista():
    (unica,) = ficou("ooo---")
    assert not unica.chegada_vista and unica.saida_vista


def test_carro_que_ficou_ate_o_fim_nao_tem_saida_vista():
    (unica,) = ficou("---ooo")
    assert unica.chegada_vista and not unica.saida_vista


def test_ocupada_logo_depois_de_vaga_sem_leitura_nao_conta_como_chegada():
    (unica,) = ficou("??ooo--")
    assert not unica.chegada_vista


def test_sem_saida_vista_conta_ate_a_ultima_leitura():
    (unica,) = ficou("---ooo")
    assert unica.minutos == 10


def test_falha_da_camera_entra_na_conta_do_tempo():
    instantes = horas(4)
    instantes[2:] = [h + timedelta(minutes=30) for h in instantes[2:]]
    (unica,) = permanencias("7", serie("-oo-"), instantes)
    assert unica.minutos == 40


def test_permanencias_recusa_tamanhos_diferentes():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        permanencias("7", serie("--"), horas(3))


def test_dois_carros_na_mesma_vaga():
    assert [p.leituras for p in ficou("-oo--ooo-")] == [2, 3]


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
    resumo = resumir(v1="--oooo--", v2="oooooooo", v3="--------", v4="-oo--ooo")
    assert resumo.leituras == 8
    assert resumo.vagas == 4
    assert resumo.ocupacao_media == pytest.approx((4 + 8 + 0 + 5) / 32)
    assert (resumo.pico_ocupadas, resumo.pico_instante) == (3, horas(3)[2])
    assert resumo.chegadas == 3
    assert resumo.rotatividade == 1.0
    assert resumo.ja_estavam == 1
    assert resumo.ainda_estao == 2
    assert resumo.nunca_usadas == ("3",)
    assert resumo.sem_leitura == 0


def test_leitura_piscando_nao_cria_carro():
    resumo = resumir(v1="oo-oo-oo-o", v2="----------")
    assert resumo.rotatividade == 0.5
    assert resumo.chegadas == 0


def test_sem_leitura_sai_do_denominador_da_ocupacao():
    resumo = resumir(v1="??oo", v2="oooo")
    assert resumo.ocupacao_media == 1.0
    assert resumo.sem_leitura == pytest.approx(2 / 8)


def test_patio_inteiro_sem_leitura():
    resumo = resumir(v1="????")
    assert resumo.ocupacao_media == 0.0
    assert resumo.nunca_usadas == ("1",)


def test_mediana_do_patio_em_minutos():
    # Saíram depois de 10, 15 e 20 minutos; o quarto ainda estava lá.
    resumo = resumir(v1="-oo-----", v2="-ooo----", v3="-oooo---", v4="-ooooooo")
    assert resumo.permanencia_mediana == 15


@pytest.mark.parametrize("series", [{}, {"1": []}])
def test_sem_leituras_e_erro(series):
    with pytest.raises(ValueError, match="não há leituras"):
        calcular(series, [])


def test_series_de_tamanhos_diferentes_sao_erro():
    with pytest.raises(ValueError, match="mesmo tamanho"):
        calcular({"1": serie("---"), "2": serie("--")}, horas(3))


def test_ocupacao_por_hora():
    series = {"1": serie("--oo"), "2": serie("oooo")}
    assert ocupacao_por_hora(series, horas(4, passo=30)) == {10: 0.5, 11: 1.0}
