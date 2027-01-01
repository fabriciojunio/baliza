# Histórico de versões

Segue o [versionamento semântico](https://semver.org/lang/pt-BR/).

## 1.1.0, 01/01/2027

### Adicionado

- Comando `baliza indicadores`: ocupação média, pico, veículos por vaga, permanência mediana,
  vagas sem uso e ocupação por hora. Os três pátios estão em
  [`docs/INDICADORES.md`](docs/INDICADORES.md).
- Painel com os mesmos números e a curva do dia pela hora da foto.
- Histórico da demonstração com a hora em que a câmera fotografou, lida do carimbo do vídeo.
- Conferência de estilo, tipos, segredos e falhas de código a cada envio.
- Registro das decisões em `docs/adr`.

### Corrigido

- O vídeo enviado ao painel ficava na pasta temporária. Agora é apagado depois da leitura.
- O segundo vídeo processado começava com as decisões do primeiro.
- `--csv` sem `--banco` não gravava nada e não avisava.

### Removido

- A dependência `plotly`, que ninguém usava.

## 1.0.0, 30/09/2026

Primeira versão: três detectores, mapa de vagas, histórico, painel e pacote de demonstração.
