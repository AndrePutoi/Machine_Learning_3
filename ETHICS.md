# Nota ética — clustering de faces

**Âmbito:** análise educativa sobre o AR Face Database (136 pessoas, adquirido em ambiente controlado com consentimento para investigação). Não é um sistema para uso real.

## Limitações
- Dataset pequeno, fundo uniforme, frontal, maioritariamente jovens; resultados não generalizam para fotografias "in the wild".
- 76 homens / 60 mulheres; sem informação de etnia/idade → não é possível medir enviesamento demográfico. Sistemas de faces têm taxas de erro desiguais entre grupos; aqui não foram testadas.
- O clustering agrupa também por luz, expressão e acessórios (ver notebook, §6–§9): um cluster **não** prova que duas imagens são da mesma pessoa.
- Look-alike ≠ identidade: semelhança visual não é evidência de parentesco ou identificação.

## Privacidade e riscos
Faces são dados biométricos (RGPD, art. 9). Agrupar imagens sem identidades pode, ainda assim, permitir seguir/relacionar pessoas (re-identificação, vigilância) e inferir atributos sensíveis.

## Uso aceitável
- Aceitável: investigação/ensino com dados consentidos, resultados agregados, sem publicar faces fora do que a licença do dataset permite.
- Não aceitável: identificação ou seguimento de pessoas, vigilância, decisões automáticas (emprego, crédito, policiamento) com base em clusters ou semelhança.
- Para qualquer implementação real seriam necessários: consentimento, avaliação de impacto (DPIA), teste de enviesamento por grupo, supervisão humana e limiares conservadores.
