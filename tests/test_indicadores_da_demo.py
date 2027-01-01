"""O que está publicado em docs e resultados precisa sair dos históricos publicados."""

import json

import pytest

from treino import indicadores_da_demo as demo


@pytest.fixture(scope="module")
def medidas():
    return {nome: demo.medir(nome) for nome in demo.BANCOS}


def test_json_publicado_e_o_que_o_codigo_calcula_hoje(medidas):
    assert json.loads(demo.SAIDA_JSON.read_text(encoding="utf-8")) == json.loads(
        json.dumps(medidas)
    )


def test_grafico_publicado_e_o_que_o_codigo_desenha_hoje(medidas):
    desenho = demo.desenhar(medidas["pucpr"], medidas["pucpr_treinado"])
    assert demo.SAIDA_SVG.read_text(encoding="utf-8") == desenho


def test_acertos_escritos_no_grafico_sao_os_medidos():
    medido = json.loads(
        (demo.RAIZ / "resultados" / "validacao_final.json").read_text(encoding="utf-8")
    )["demo"]["pucpr"]
    desenho = demo.SAIDA_SVG.read_text(encoding="utf-8")
    for detector in ("veiculos", "vagas-experimento"):
        assert f"acerta {medido[detector]['acuracia'] * 100:.1f}%".replace(".", ",") in desenho


def test_tabela_do_documento_bate_com_o_json(medidas):
    texto = (demo.RAIZ / "docs" / "INDICADORES.md").read_text(encoding="utf-8")
    for nome in demo.BANCOS:
        ocupacao = f"{medidas[nome]['ocupacao_media'] * 100:.1f}%".replace(".", ",")
        rotatividade = f"{medidas[nome]['rotatividade']:.2f}".replace(".", ",")
        assert ocupacao in texto and rotatividade in texto, nome
