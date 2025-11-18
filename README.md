# Inteli - Instituto de Tecnologia e Liderança 

<p align="center">
<a href= "https://www.inteli.edu.br/"><img src="assets/inteli.png" alt="Inteli - Instituto de Tecnologia e Liderança" border="0"></a>
</p>

# Ctrl+Chilli

## Malaguetos

## 🧑‍🎓 Integrantes: 

- <a href="https://www.linkedin.com/in/erik-taquemori-vieira-243b76350/">Erik Taquemori</a>
- <a href="https://www.linkedin.com/in/lavinia-mendonca/">Lavínia Mendonça</a>
- <a href="https://www.linkedin.com/in/llorengarcia/">Lorena Garcia</a> 
- <a href="https://www.linkedin.com/in/lucas-cofcewicz-faria-65b221310/">Lucas Cofcewicz</a> 
- <a href="https://www.linkedin.com/in/marcos-vinicius-m-silva/">Marcos Marcondes</a>
- <a href="https://www.linkedin.com/in/paulo-henrique0601/">Paulo Fernandes</a> 
- <a href="https://github.com/ViniCadena1405">Vinicius Cadena</a>

## 🧑‍🏫 Professores:

### Orientador(a)

- <a href="https://www.linkedin.com/in/laizaribeiro/">Laiza Ribeiro</a>

### Instrutores

- <a href="https://www.linkedin.com/in/bruna-mayer/">Bruna Mayer</a> 
- <a href="https://www.linkedin.com/in/cristiano-benites-ph-d-687647a8/">Cristiano Benites</a>
- <a href="https://www.linkedin.com/in/geraldo-magela-severino-vasconcelos-22b1b220/">Geraldo Vasconcelos</a> 
- <a href="https://www.linkedin.com/in/marcelo-gon%C3%A7alves-phd-a550652/">Marcelo Gonçalves</a>
- <a href="https://www.linkedin.com/in/pedroteberga/">Pedro Teberga</a> 


## 📝 Descrição

&emsp;O Ctrl+Chilli é um modelo preditivo desenvolvido para a Chilli Beans, a maior rede especializada em óculos e acessórios da América Latina. A solução foi criada para impulsionar o desempenho comercial da empresa, que enfrenta desafios relacionados ao fluxo e à conversão de suas Óticas de Rua. O modelo de loja de rua é recente e com baixa familiaridade por parte do consumidor, o que dificulta a atração de clientes e a conversão efetiva em vendas. A ausência de um histórico robusto nessas unidades reforça a necessidade de análises mais profundas que considerem fatores socioeconômicos e geográficos locais.

&emsp;O projeto soluciona este problema ao fornecer uma estratégia de expansão e otimização baseada em dados, utilizando um modelo de análise de vendas que combina dados históricos com variáveis socioeconômicas e geográficas para mapear os fatores que influenciam o sucesso de uma loja. A solução permite à Chilli Beans identificar regiões de alto potencial e localizar lojas com risco de baixa performance e oportunidades de expansão, fornecendo insights cruciais para o planejamento estratégico.

<b>Link para vídeo demonstrativo:</b> <a href="https://inteli.edu.br">Coloque seu link aqui</a>

## 📁 Estrutura de pastas

Dentre os arquivos presentes na raiz do projeto, definem-se:

- <b>readme.md</b>: Arquivo que serve como guia e explicação geral sobre o projeto (o mesmo que você está lendo agora).

- <b>assets</b>: Todas as imagens e mídias utilizadas nos notebooks e documentação são posicionadas aqui.

- <b>documents</b>: Aqui estarão todos os documentos do projeto. 

- <b>notebooks</b>: Todos os Jupyter Notebooks criados para desenvolvimento do projeto.

## 💻 Execução dos projetos

### Passos para execução localmente

1. Clone o repositório do projeto:
   ```bash
   git clone https://github.com/Inteli-College/2025-2A-T17-IN03-G01/tree/docs/readme
    ``` 
Antes de coninuar certifique-se de ter o Python instalado em sua máquina. Você pode baixar a versão mais recente do Python em [python.org](https://www.python.org/downloads/). Além disso, é tenha certeza que o jupyter notebook está instalado. Caso não tenha, você pode instalar a extensão diretamento pelo visual studio code, abrindo a aba de extensões e buscando por "Jupyter notebooks".

2. Crie um ambiente virtual (opcional, mas recomendado):
   ```bash
   python -m venv .venv
   source venv/bin/activate  # No Windows: .\.venv\scripts\activate
   ```

3. Baixe os Pré‑requisitos
Execute o seguinte comando para instalar as dependências necessárias:
```bash
pip install -r requirements.txt
```

4. Gerando / Disponibilizando o Modelo
O script espera um arquivo de modelo salvo em (ordem de busca):
1. Caminho literal informado em `--model`
2. `models/<nome>.joblib`
3. `notebooks/models/<nome>.joblib`

Padrão do repositório atual: `notebooks/models/chilli_beans_location_predictor.joblib`

Se o modelo for um **regressor** (caso atual), ele deve ter sido treinado para prever o *score* (0–100). Se for um **classificador**, deve expor `predict_proba`. O script ajusta automaticamente a lógica de interpretação.

Você pode usar outra localização passando:
```bash
python src/predict_location.py --model caminho/do/modelo.joblib --json '{...}'
```

5. Estrutura de Features (Adaptação Dinâmica)
O script agora detecta dinamicamente as features reais do modelo via `feature_names_in_` (quando disponível). Para o modelo atual, as 11 features canônicas são:

| Tipo | Nome (modelo) | Sinônimos aceitos (input) |
|------|---------------|---------------------------|
| Numérica | valor_medio | valor_compra_mean |
| Numérica | valor_std | valor_compra_std |
| Numérica | valor_total | valor_compra_sum |
| Numérica | preco_medio | preco_produto_mean |
| Numérica | preco_std | preco_produto_std |
| Categórica | estado_loja_<lambda> | estado_loja_mode |
| Categórica | regiao_cliente_<lambda> | regiao_cliente_mode |
| Categórica | lojas_tipo_<lambda> | lojas_tipo_mode |
| Categórica | categoria_chilli_<lambda> | categoria_chilli_mode |
| Numérica | total_clientes | ID_Cliente_nunique |
| Numérica | variedade_produtos | nome_produto_nunique |

Se no futuro o modelo for salvo com os nomes agregados (ex.: `valor_compra_mean` etc.), o script continuará aceitando os nomes originais. Assim, **qualquer uma das duas formas funcionará**.

| Tipo | Nome interno | Sinônimos aceitos |
|------|--------------|------------------|
| Numérica | valor_compra_mean | valor_medio |
| Numérica | valor_compra_std | valor_std |
| Numérica | valor_compra_sum | valor_total |
| Numérica | preco_produto_mean | preco_medio |
| Numérica | preco_produto_std | preco_std |
| Categórica | estado_loja_mode | estado_loja_<lambda> |
| Categórica | regiao_cliente_mode | regiao_cliente_<lambda> |
| Categórica | lojas_tipo_mode | lojas_tipo_<lambda> |
| Categórica | categoria_chilli_mode | categoria_chilli_<lambda> |
| Numérica | ID_Cliente_nunique | total_clientes |
| Numérica | nome_produto_nunique | variedade_produtos |

Exiba a lista detectada diretamente via script:
```bash
python src/predict_location.py --show-features
```

6. Formas de Execução
### 6.1 JSON Inline (uma localização)
```bash
python src/predict_location.py --json '{"valor_medio":300,"valor_std":150,"valor_total":55000,"preco_medio":305,"preco_std":185,"estado_loja_<lambda>":"SP","regiao_cliente_<lambda>":"METROPOLITANA DE SAO PAULO","lojas_tipo_<lambda>":"LOJA","categoria_chilli_<lambda>":"OCULOS","total_clientes":95,"variedade_produtos":130}'
```

### 6.2 Múltiplas localizações (lista JSON)
```bash
python src/predict_location.py --json '[
 {"valor_medio":300,"valor_std":150,"valor_total":55000,"preco_medio":305,"preco_std":185,"estado_loja_<lambda>":"SP","regiao_cliente_<lambda>":"METROPOLITANA DE SAO PAULO","lojas_tipo_<lambda>":"LOJA","categoria_chilli_<lambda>":"OCULOS","total_clientes":95,"variedade_produtos":130},
 {"valor_medio":280,"valor_std":140,"valor_total":43000,"preco_medio":315,"preco_std":176,"estado_loja_<lambda>":"RJ","regiao_cliente_<lambda>":"RIO DE JANEIRO","lojas_tipo_<lambda>":"QUIOSQUE","categoria_chilli_<lambda>":"OCULOS","total_clientes":88,"variedade_produtos":120}
]'
```

### 6.3 Arquivo JSON
`entrada.json`:
```json
[
  {
    "valor_medio": 310.2,
    "valor_std": 160.5,
    "valor_total": 52000,
    "preco_medio": 298.7,
    "preco_std": 180.1,
    "estado_loja_<lambda>": "RJ",
    "regiao_cliente_<lambda>": "RIO DE JANEIRO",
    "lojas_tipo_<lambda>": "QUIOSQUE",
    "categoria_chilli_<lambda>": "OCULOS",
    "total_clientes": 92,
    "variedade_produtos": 125
  }
]
```
Execução:
```bash
python src/predict_location.py --file entrada.json
```

### 6.4 Arquivo CSV
`entrada.csv`:
```csv
valor_medio,valor_std,valor_total,preco_medio,preco_std,estado_loja_<lambda>,regiao_cliente_<lambda>,lojas_tipo_<lambda>,categoria_chilli_<lambda>,total_clientes,variedade_produtos
310.2,160.5,52000,298.7,180.1,RJ,RIO DE JANEIRO,QUIOSQUE,OCULOS,92,125
```
Execução:
```bash
python src/predict_location.py --file entrada.csv
```

### 6.5 Modo Interativo
```bash
python src/predict_location.py --interactive
```

### 6.6 Apenas a probabilidade (ou score normalizado)
```bash
python src/predict_location.py --json '{"valor_medio":300,...}' --prob-only
```
Se o modelo for regressivo, o valor exibido será `score/100`.

7. Exportação de Resultados e Métricas
### 7.1 JSON completo
```bash
python src/predict_location.py --json '{"valor_medio":300,...}' --output resultados.json
```
Estrutura:
```json
{
  "metrics": { "mean_probability": 0.73, ... },
  "predictions": [
    {
      "valor_medio": 300,
      "norm_valor_compra_mean": 300,
      "probability": 0.7312,
      "is_good_location": true,
      "confidence": "Alta",
      "recommendation": "RECOMENDADO"
    }
  ]
}
```

### 7.2 CSV + métricas separadas
```bash
python src/predict_location.py --json '{"valor_medio":300,...}' --output resultados.csv --output-format csv
```
Gerará:
- `resultados.csv` (linhas)  
- `resultados.csv.metrics.json` (métricas agregadas)

### 7.3 Somente métricas (sem linhas)
```bash
python src/predict_location.py --file entrada.json --output resumo.json --summary-only
```

8. Métricas Agregadas Disponíveis
| Campo | Descrição |
|-------|-----------|
| total_items | Número de localizações processadas com sucesso |
| mean_probability | Média da probabilidade prevista (classe positiva) |
| min_probability / max_probability | Mínimo / máximo das probabilidades |
| positive_rate | Proporção de predições positivas (is_good_location) |
| confidence_distribution | Contagem por faixa (Alta/Média/Baixa) |
| recommendation_distribution | Contagem por RECOMENDADO / CUIDADO / NÃO RECOMENDADO |

9. Interpretação dos Resultados
Campos relevantes:
- `is_good_location`: Decisão booleana derivada (>=0.5)
- `probability`: 
  - Classificador: probabilidade real da classe positiva
  - Regressor: `score/100` (score limitado a [0,100])
- `model_mode`: 'classifier' ou 'regressor'
- Limiares recomendados (ajustáveis):
  - ≥ 0.70 → RECOMENDADO
  - 0.30–0.69 → CUIDADO
  - < 0.30 → NÃO RECOMENDADO
- Confiança (|prob - 0.5|):
  - > 0.30 → Alta
  - > 0.10 → Média
  - ≤ 0.10 → Baixa

Se desejar utilizar thresholds baseados em distribuição real do score, considere calcular quantis do conjunto de treinamento e substituir os valores fixos acima.

10. Tratamento de Erros Comuns
| Mensagem | Causa | Solução |
|----------|-------|---------|
| Modelo não encontrado | Arquivo .joblib ausente ou caminho errado | Salvar modelo em `models/` ou usar `--model` |
| As seguintes features obrigatórias estão faltando | Campo(s) não fornecido(s) | Incluir todas as 11 features (ou seus sinônimos) |
| Valores inválidos ou não numéricos | Campo numérico com texto | Ajustar para número (ponto decimal) |
| JSON inválido | Quebra de aspas ou vírgulas | Validar em um parser online |

11. Uso em Outro Script Python
```python
from predict_location import predict_location_quality
entrada = {
  'valor_medio': 300,
  'valor_std': 150,
  'valor_total': 55000,
  'preco_medio': 305,
  'preco_std': 185,
  'estado_loja_<lambda>': 'SP',
  'regiao_cliente_<lambda>': 'METROPOLITANA DE SAO PAULO',
  'lojas_tipo_<lambda>': 'LOJA',
  'categoria_chilli_<lambda>': 'OCULOS',
  'total_clientes': 95,
  'variedade_produtos': 130
}
print(predict_location_quality(entrada))
```
Saída típica (regressor):
```json
{
  "is_good_location": false,
  "probability": 0.1554,
  "confidence": "Alta",
  "recommendation": "NÃO RECOMENDADO",
  "model_path": "notebooks/models/chilli_beans_location_predictor.joblib",
  "model_mode": "regressor"
}
```

12. Exit Codes
| Código | Significado |
|--------|-------------|
| 0 | Execução bem-sucedida |
| 1 | Erro de parsing, I/O ou exportação |

13. Checklist Rápido
1. Instalar dependências
2. Garantir modelo salvo em `notebooks/models/`
3. Montar JSON/CSV com 11 features (sinônimos permitidos em qualquer direção)
4. Rodar script com modo desejado
5. (Opcional) Exportar resultados com `--output`

### Passos para execução no Google Colab
1. Acesse o Google Colab: [https://colab.research.google.com/](https://colab.research.google.com/)
2. Clique em "File" (Arquivo) > "Open notebook" (Abrir notebook).
3. Selecione a aba "GitHub".
4. Cole a URL do repositório do projeto na barra de pesquisa e pressione Enter.
5. Selecione o notebook que deseja abrir e clique em "Open" (Abrir).
6. Certifique-se de que todas as dependências necessárias estão instaladas no ambiente do Colab. Você pode instalar pacotes adicionais usando comandos `!pip install nome-do-pacote` diretamente em uma célula do notebook.



## 🗃 Histórico de lançamentos

### 0.5.0 - 10/10/2025
* Lançamento da primeira versão do modelo preditivo com documentação.
### 0.4.0 - 26/09/2026
* Comparação de modelos preditivos
### 0.3.0 - 12/09/202
* Preparação de dados e modelo preditivo preliminar
### 0.2.0 - 29/08/2024
* Análise exploratória e levantamento de hipóteses
### 0.1.0 - 15/08/2024
* Documentação de entendimento do negócio

## 📋 Licença/License

<img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/cc.svg?ref=chooser-v1"><img style="height:22px!important;margin-left:3px;vertical-align:text-bottom;" src="https://mirrors.creativecommons.org/presskit/icons/by.svg?ref=chooser-v1"><p xmlns:cc="http://creativecommons.org/ns#" xmlns:dct="http://purl.org/dc/terms/"><a property="dct:title" rel="cc:attributionURL" href="">Ctrl+Chilli</a> by <a rel="cc:attributionURL dct:creator" property="cc:attributionName" href="https://github.com/Intelihub/Template_M2">Inteli</a>, <a href="https://www.linkedin.com/in/erik-taquemori-vieira-243b76350/">Erik Taquemori<</a>, <a href="https://www.linkedin.com/in/lav%C3%ADnia-mendon%C3%A7a-b4b977243/">Lavínia Mendonça</a>, <a href="https://www.linkedin.com/in/llorengarcia/">Lorena Garcia</a>, <a href="https://www.linkedin.com/in/lucas-cofcewicz-faria-65b221310/">Lucas Cofcewicz</a>, <a href="https://www.linkedin.com/in/marcos-vinicius-m-silva/">Marcos Marcondes</a>, <a href="https://www.linkedin.com/in/paulo-henrique0601/">Paulo Fernandes</a>, <a href="https://github.com/ViniCadena1405">Vinicius Cadena</a> is licensed under <a href="http://creativecommons.org/licenses/by/4.0/?ref=chooser-v1" target="_blank" rel="license noopener noreferrer" style="display:inline-block;">Attribution 4.0 International</a>.</p>
