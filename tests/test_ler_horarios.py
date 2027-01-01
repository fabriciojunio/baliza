from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from treino.ler_horarios import (
    ALTURA_FAIXA,
    BASE,
    DIA,
    ESCALA,
    FONTE,
    MARGEM,
    conferir,
    melhor_sequencia,
    notas_dos_digitos,
    notas_dos_segundos,
)


def faixa_com(texto, fundo=90):
    faixa = np.full((ALTURA_FAIXA, 300), fundo, dtype=np.uint8)
    cv2.putText(faixa, texto, (MARGEM, ALTURA_FAIXA - BASE), FONTE, ESCALA, 255, 1, cv2.LINE_AA)
    return faixa


def segundos(texto):
    hora, minuto, segundo = (int(p) for p in texto.split())
    return hora * 3600 + minuto * 60 + segundo


@pytest.mark.parametrize("hora", ["10 40 06", "23 59 58", "00 00 00", "17 35 24", "08 12 49"])
def test_le_o_horario_desenhado(hora):
    notas = notas_dos_segundos(notas_dos_digitos(faixa_com(f"2013-01-17 {hora}")))
    assert int(np.argmax(notas)) == segundos(hora)


def test_ritmo_resolve_o_digito_coberto():
    notas = []
    for minuto in (0, 5, 10):
        n = np.full(DIA, -1.0)
        n[segundos(f"11 {minuto:02d} 07")] = 5.0
        notas.append(n)
    # No quadro do meio, o 8 combina um pouco mais do que o 5, por causa do fundo.
    notas[1][segundos("11 08 07")] = 5.1
    assert melhor_sequencia(notas) == [segundos(f"11 {m} 07") for m in ("00", "05", "10")]


def test_imagem_clara_vence_o_ritmo():
    notas = []
    for hora in ("11 00 07", "11 25 08"):
        n = np.full(DIA, -1.0)
        n[segundos(hora)] = 5.0
        notas.append(n)
    assert melhor_sequencia(notas) == [segundos("11 00 07"), segundos("11 25 08")]


def test_sequencia_nunca_volta_no_tempo():
    gerador = np.random.default_rng(7)
    sequencia = melhor_sequencia([gerador.random(DIA) for _ in range(6)])
    assert all(a < b for a, b in zip(sequencia, sequencia[1:], strict=False))


def patio(quadros, primeira, ultima):
    return {"quadros_no_video": quadros, "primeira_foto": primeira, "ultima_foto": ultima}


def test_conferir_aceita_falha_da_camera_em_multiplo_de_cinco_minutos():
    inicio = datetime(2013, 1, 17, 10, 0, 0)
    horarios = [inicio, inicio + timedelta(minutes=5), inicio + timedelta(minutes=30, seconds=1)]
    assert conferir(horarios, patio(3, "2013-01-17_10_00_00", "2013-01-17_10_30_01")) == []


def test_conferir_aponta_cada_problema():
    inicio = datetime(2013, 1, 17, 10, 0, 0)
    horarios = [inicio, inicio + timedelta(minutes=8), inicio + timedelta(minutes=5)]
    problemas = conferir(horarios, patio(4, "2013-01-17_10_00_00", "2013-01-17_10_30_00"))
    assert len(problemas) == 4
