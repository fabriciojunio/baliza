"""Arquivo enviado pelo painel, que some do disco assim que a leitura termina.

Foto e vídeo de pátio podem mostrar placa, e placa leva a uma pessoa. O histórico já
não guarda imagem nenhuma; o arquivo que o usuário envia segue a mesma regra.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

EXTENSOES = frozenset({".jpg", ".jpeg", ".png", ".mp4", ".avi", ".mkv"})
TAMANHO_MAXIMO = 200 * 1024 * 1024


@contextmanager
def arquivo_temporario(nome: str, conteudo: bytes) -> Iterator[Path]:
    """Grava o envio num arquivo e o apaga na saída, com erro ou sem erro.

    Do nome enviado só se aproveita a extensão: o resto é escolhido pelo sistema, e
    assim um nome como `../../x.mp4` não tem para onde apontar.
    """
    extensao = Path(nome).suffix.lower()
    if extensao not in EXTENSOES:
        raise ValueError(f"tipo de arquivo não aceito: {extensao or 'sem extensão'}")
    if not conteudo:
        raise ValueError("o arquivo enviado está vazio")
    if len(conteudo) > TAMANHO_MAXIMO:
        raise ValueError(f"o arquivo passa de {TAMANHO_MAXIMO // 1024**2} MB")

    with tempfile.NamedTemporaryFile(delete=False, suffix=extensao) as arquivo:
        caminho = Path(arquivo.name)
        arquivo.write(conteudo)
    try:
        yield caminho
    finally:
        caminho.unlink(missing_ok=True)
