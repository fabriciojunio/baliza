# 2. Cada mapa de vagas guarda o detector medido naquela câmera

Situação: aceita.

## Contexto

Nenhum detector ganha em todo lugar. Na PUCPR o geral acerta 43,5% e o treinado 98,0%; numa
câmera nova a ordem se inverte. Deixar a escolha para quem roda o programa é pedir erro.

## Decisão

O arquivo do mapa leva, junto do contorno das vagas, o detector e os pesos que mediram melhor
naquela câmera. A linha de comando e o painel usam essa recomendação e dizem qual escolheram.

## Consequências

- Câmera nova começa com o detector geral até alguém medir.
- A escolha foi feita com os mesmos dias da demonstração, então o acerto publicado por câmera
  descreve a demonstração, e não promete o mesmo em outro dia.
