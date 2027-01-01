from pathlib import Path

import pytest

from baliza import envio
from baliza.envio import arquivo_temporario


def test_grava_o_conteudo_enviado():
    with arquivo_temporario("patio.mp4", b"quadros") as caminho:
        assert caminho.read_bytes() == b"quadros"


def test_apaga_ao_terminar():
    with arquivo_temporario("patio.mp4", b"quadros") as caminho:
        pass
    assert not caminho.exists()


def test_apaga_tambem_quando_a_leitura_falha():
    guardado: list[Path] = []
    with pytest.raises(RuntimeError), arquivo_temporario("patio.mp4", b"quadros") as caminho:
        guardado.append(caminho)
        raise RuntimeError("vídeo corrompido")
    assert not guardado[0].exists()


@pytest.mark.parametrize("nome", ["../../fora.mp4", "C:\\Windows\\x.mp4", "/etc/senha.png"])
def test_nome_enviado_nao_escolhe_a_pasta(nome):
    with arquivo_temporario(nome, b"x") as caminho:
        assert caminho.parent == Path(envio.tempfile.gettempdir())


@pytest.mark.parametrize("nome", ["roteiro.py", "patio.mp4.exe", "sem_extensao", ""])
def test_recusa_tipo_que_nao_e_imagem_nem_video(nome):
    with pytest.raises(ValueError, match="não aceito"), arquivo_temporario(nome, b"x"):
        pass


def test_aceita_extensao_em_maiuscula():
    with arquivo_temporario("FOTO.JPG", b"x") as caminho:
        assert caminho.suffix == ".jpg"


def test_recusa_arquivo_vazio():
    with pytest.raises(ValueError, match="vazio"), arquivo_temporario("patio.mp4", b""):
        pass


def test_recusa_arquivo_acima_do_limite(monkeypatch):
    monkeypatch.setattr(envio, "TAMANHO_MAXIMO", 3)
    with pytest.raises(ValueError, match="passa de"), arquivo_temporario("patio.mp4", b"1234"):
        pass
