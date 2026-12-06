# Chunks para recuperação de informação jurídica

Este repositório reúne os chunks usados no artigo [Structural Segmentation for Brazilian Legal Document Retrieval](https://arxiv.org/pdf/2610.18622). Os documentos são segmentados por sua estrutura jurídica para serem usados como unidades de recuperação.

## O que está neste repositório

As pastas `normastcu/` e `ulysses/` contêm os chunks gerados para cada base. Em `chunks/`, cada estratégia tem sua própria pasta:

- `hierarchical_chunks`: representação hierárquica, com unidades em diferentes níveis da estrutura do documento.
- `core_chunks_full_context`: unidades centrais com contexto completo.
- `core_chunks_metadata`: unidades centrais com metadados do documento, como título e ementa quando disponíveis.
- `core_chunks_no_context`: unidades centrais sem contexto adicional.

Os chunks estão em arquivos JSONL compactados com gzip e divididos em partes numeradas, como `chunks_1.jsonl.gz`, `chunks_2.jsonl.gz` etc. Ao descompactar, cada linha continua sendo um registro JSON completo. As bases originais completas não estão incluídas e podem ser obtidas em:

- [Ulysses-RFCorpus](https://huggingface.co/datasets/ufca-llms/Ulysses-RFCorpus)
- [NormasTCU](https://huggingface.co/datasets/LeandroRibeiro/NormasTCU)

## Carregar uma estratégia

A função `load_chunks` no arquivo [`read_chunks.py`](read_chunks.py) lê as partes `.jsonl.gz` de uma pasta e as agrega em uma lista de registros Python:

```python
from read_chunks import load_chunks

chunks = load_chunks("normastcu/chunks/core_chunks_full_context")
print(len(chunks))
print(chunks[0])

chunks = load_chunks("ulysses/chunks/hierarchical_chunks")
print(len(chunks))
print(chunks[0])
```

## Calcular métricas dos runs

O script [`avaliar_runs_chunks.py`](avaliar_runs_chunks.py) percorre recursivamente os arquivos JSON em `normastcu/runs/` e `ulysses/runs/`. Para cada query, ordena os chunks pelo score, converte cada ID de chunk para a chave do documento (parte anterior a `::`), mantém a primeira ocorrência de cada documento e recalcula o ranking no nível do documento.

O cálculo chama `metricas()` de [`metricas.py`](metricas.py), usando os julgamentos JSONL em `normastcu/normastcu_qrels_test.jsonl` e `ulysses/ulysses_qrels_test.jsonl`. Antes da importação, o script verifica se `metricas.py` existe; se estiver ausente, baixa uma cópia do repositório `ir-from-scratch`. Instale `pandas`, necessário para ler qrels e executar `metricas.py`:

```bash
python -m pip install pandas
python avaliar_runs_chunks.py
```

O script salva as métricas por query e as médias por run em [`resultados_metricas_runs.json`](resultados_metricas_runs.json), além de gerar a [tabela Markdown consolidada](resultados_metricas_runs_consolidadas.md). O Markdown tem uma seção para cada base e uma tabela para cada estratégia, com os quatro modelos nas linhas. As colunas são `P@k`, `MAP@k`, `R@k`, `nDCG@k`, `MRR@k` e `MRR`; o padrão é `k=10` e três casas decimais.

É possível calcular outros valores de `k` ou limitar a execução a uma base:

```bash
python avaliar_runs_chunks.py --k 5 10 20
python avaliar_runs_chunks.py --dataset normastcu --k 10
```

Os caminhos dos arquivos JSON e Markdown podem ser alterados com `--saida` e `--saida-md`; a precisão do Markdown pode ser ajustada com `--decimais`.

## Geração dos chunks

O método de representação em múltiplas camadas segue a proposta de [Unlocking Legal Knowledge with Multi-Layered Embedding-Based Retrieval](https://arxiv.org/abs/2411.07739). Os scripts [`normastcu/normastcu_tree.py`](normastcu/normastcu_tree.py) e [`ulysses/ulysses_tree.py`](ulysses/ulysses_tree.py) interpretam a estrutura jurídica e geram árvores e chunks hierárquicos. Eles precisam dos arquivos das bases originais, que devem ser obtidos separadamente nos links acima; os comandos não baixam as bases.

Os scripts usam a biblioteca padrão do Python. O parser de NormasTCU também usa `lxml` se ela estiver instalada; sem ela, recorre ao parser alternativo incluído no script. Use Python 3.10 ou superior.

### NormasTCU

O script lê o CSV da base, incluindo campos como `KEY`, `TITULO` e `TEXTONORMA`. `parse` exporta uma árvore por norma. `chunks` também lê o CSV e constrói as árvores durante a geração; ele não depende do arquivo criado pelo comando `parse`.

```bash
python normastcu/normastcu_tree.py parse /caminho/para/docs.csv --out trees.jsonl
python normastcu/normastcu_tree.py chunks /caminho/para/docs.csv --out chunks.jsonl --layers document_component,basic_unit_hierarchy,basic_unit,basic_unit_component,enumeration
python normastcu/normastcu_tree.py audit-articles /caminho/para/docs.csv --out article_audit.jsonl
```

O parser usa `TEXTONORMA` para montar a árvore e gerar os chunks. Atualmente, não inclui `TEXTOANEXO`. Por isso, os layers `document` e `document_component::main_text` cobrem o mesmo texto. O layer `document` é omitido no comando acima para evitar essa duplicação e manter `main_text`; no código atual, quando chunks com o mesmo texto são emitidos, o primeiro é mantido.

O layer `document` pode ser útil se futuramente a árvore passar a representar também anexos. Nesse caso, omita `--layers` para usar os layers padrão, que incluem `document`. `audit-articles` grava dados para auditar a identificação de artigos.

Cada registro de chunk inclui identificadores e posição na hierarquia (`chunk_id`, `doc_key`, `layer`, `node_type`, `node_id`, `label`, `parent_chunk_id`, `path`, `path_types`, `ancestor_node_ids`, `covered_node_ids`), os textos (`context_text`, `content_text`, `text`), `metadata` e `parser_stats`.

Consulte todas as opções com:

```bash
python normastcu/normastcu_tree.py --help
```

### Ulysses-RFCorpus

O script lê um JSONL com um documento por linha. Cada registro deve conter `text` e um identificador em `id` ou `_id`; `title` é usado quando disponível. `preprocess` é opcional: normaliza o texto e remove blocos de assinatura antes de exportar. `parse` grava árvores; `chunks` processa os documentos e grava chunks hierárquicos.

```bash
python ulysses/ulysses_tree.py preprocess /caminho/para/documentos.jsonl --out ulysses_preprocessed.jsonl
python ulysses/ulysses_tree.py parse ulysses_preprocessed.jsonl --out ulysses_trees.jsonl
python ulysses/ulysses_tree.py chunks ulysses_preprocessed.jsonl --out ulysses_hierarchical.jsonl --layers document_component,basic_unit_hierarchy,basic_unit,basic_unit_component,enumeration
python ulysses/ulysses_tree.py audit ulysses_preprocessed.jsonl --out ulysses_audit.jsonl
```

O layer `document` do Ulysses representa o texto completo da proposta. `document_component` separa o texto principal e a justificativa. Assim, diferentemente de NormasTCU, `document` não é necessariamente duplicado por `main_text`. Inclua-o quando quiser indexar também a proposta completa; o comando acima usa explicitamente os layers estruturais e de componentes.

Consulte as opções com:

```bash
python ulysses/ulysses_tree.py --help
```

Em ambos os scripts, `chunks --layers` seleciona camadas da representação hierárquica. Sem essa opção, o comando inclui todas as camadas padrão, inclusive `document`.

### Variantes core do Ulysses

O notebook [`ulysses/1-Filtrar chunks.ipynb`](<ulysses/1-Filtrar chunks.ipynb>) filtra o JSONL hierárquico e cria as três estratégias core do Ulysses. Ele não substitui `ulysses_tree.py`: primeiro gere os chunks hierárquicos; depois execute as células do notebook.

O notebook espera, por padrão, `./dados/chunks/chunks.jsonl`; ajuste `INPUT_FILE` para o JSONL hierárquico gerado. Como os arquivos deste repositório estão divididos em partes, junte-as em ordem numérica antes de apontar o notebook para o arquivo agregado.

O primeiro filtro mantém chunks de artigos completos e justificativas. Para documentos sem artigos, mantém o chunk `main_text` e as justificativas. Isso gera `chunks_apenas_artigos_com_historico_completo.jsonl`. A segunda etapa cria:

- `chunks_apenas_artigos_sem_historico.jsonl`, removendo do campo `text` o contexto inicial entre colchetes;
- `chunks_apenas_artigos_com_titulo_e_ementa.jsonl`, mantendo no contexto inicial apenas o conteúdo até o segundo `|`.

A extração de título e ementa é heurística: o próprio notebook registra que pipes no conteúdo entre colchetes podem produzir resultados incorretos. As transformações alteram o campo `text`; os demais campos de cada registro são preservados. Os caminhos de entrada e saída estão definidos no início das células e devem ser ajustados para o ambiente local.

O repositório não contém um notebook equivalente para filtrar os chunks core de NormasTCU. O CLI de `normastcu_tree.py` gera chunks hierárquicos; não oferece um comando próprio para reproduzir as três variantes `core_chunks_*` dessa base.

Os arquivos `test_normastcu_tree.py` e `test_ulysses_tree.py` são testes dos respectivos parsers, não scripts de geração.

Para executá-los, entre na pasta correspondente e rode:

```bash
cd normastcu
python -m unittest test_normastcu_tree.py

cd ../ulysses
python -m unittest test_ulysses_tree.py
```
