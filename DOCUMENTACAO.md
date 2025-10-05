# Tech Challenge - Fine-tuning Foundation Model

**Pós-Graduação em Inteligência Artificial**

**Dataset:** AmazonTitles-1.3MM

**Objetivo:** Executar fine-tuning de um foundation model para responder perguntas sobre produtos Amazon com base em títulos e descrições.

---

## 📋 Índice

1. [Visão Geral do Projeto](#visão-geral-do-projeto)
2. [Seleção do Dataset](#seleção-do-dataset)
3. [Preparação do Dataset](#preparação-do-dataset)
4. [Foundation Model Escolhido](#foundation-model-escolhido)
5. [Processo de Fine-tuning](#processo-de-fine-tuning)
6. [Sistema de Q&A](#sistema-de-qa)
7. [Resultados e Avaliação](#resultados-e-avaliação)
8. [Como Executar](#como-executar)
9. [Estrutura do Projeto](#estrutura-do-projeto)

---

## 🎯 Visão Geral do Projeto

Este projeto implementa um sistema completo de fine-tuning de um foundation model para responder perguntas sobre produtos da Amazon. O fluxo completo inclui:

1. **Download e análise** do dataset AmazonTitles-1.3MM
2. **Preparação e limpeza** dos dados (colunas title e content)
3. **Teste baseline** do modelo pré-treinado (sem fine-tuning)
4. **Fine-tuning** do modelo com dados de produtos Amazon
5. **Sistema de Q&A** para inferência com modelo treinado
6. **Comparação** entre modelo baseline e fine-tuned

---

## 📊 Seleção do Dataset

### Dataset: AmazonTitles-1.3MM

**Descrição:**
O dataset AmazonTitles-1.3MM consiste em consultas textuais reais de usuários e títulos associados de produtos relevantes encontrados na Amazon, junto com suas descrições. Os dados foram coletados com base em ações implícitas ou explícitas dos usuários.

**Características:**
- **Tamanho:** Aproximadamente 1,3 milhão de registros
- **Fonte:** Google Drive (fornecido no enunciado)
- **Formato:** JSON Lines (JSONL)
- **Arquivo utilizado:** `trn.json`

**Estrutura dos dados:**
```json
{
  "title": "Título do produto Amazon",
  "content": "Descrição detalhada do produto",
  ...
}
```

**Colunas utilizadas:**
- `title`: Título do produto
- `content`: Descrição detalhada do produto

**Justificativa da escolha:**
1. Dataset real com dados de produção
2. Grande volume de dados para treinamento robusto
3. Domínio específico (e-commerce) ideal para fine-tuning
4. Pares título-descrição bem estruturados

---

## 🔧 Preparação do Dataset

### Processo de Limpeza

O script `prepare_data.py` realiza as seguintes etapas:

#### 1. Carregamento dos Dados
- Leitura do arquivo `trn.json` linha por linha
- Parsing de cada linha JSON
- Tratamento de erros de decodificação

#### 2. Limpeza de Texto
Aplicada às colunas `title` e `content`:
- Remoção de espaços múltiplos
- Normalização de espaços em branco
- Remoção de caracteres especiais em excesso
- Trim de espaços no início e fim

#### 3. Remoção de Dados Inválidos
- Linhas com valores nulos (NaN)
- Títulos ou descrições vazias
- Duplicatas baseadas no título

#### 4. Criação de Prompts
Cada registro é transformado em um par pergunta-resposta:
```json
{
  "input": "Qual é a descrição do produto: [TÍTULO]?",
  "output": "[CONTEÚDO/DESCRIÇÃO]",
  "title": "[TÍTULO]"
}
```

#### 5. Divisão do Dataset
- **Treino:** 80% dos dados
- **Validação:** 10% dos dados
- **Teste:** 10% dos dados

**Parâmetros configuráveis:**
```python
MAX_SAMPLES = 50000  # Número máximo de amostras (None para todas)
```

### Estatísticas do Dataset Processado

Após a limpeza e preparação:
- Registros totais: ~50.000 (configurável)
- Comprimento médio dos títulos: ~50-80 caracteres
- Comprimento médio das descrições: ~200-500 caracteres
- Formato: JSONL (JSON Lines)

### Arquivos Gerados

```
data/processed/
├── prompts.jsonl      # Dataset completo formatado
├── train.jsonl        # 80% - Treinamento
├── val.jsonl          # 10% - Validação
└── test.jsonl         # 10% - Teste
```

---

## 🤖 Foundation Model Escolhido

### Modelo: T5 (Text-to-Text Transfer Transformer)

**Variante utilizada:** `t5-small`

**Justificativa da escolha:**

#### 1. Arquitetura Adequada
- T5 trata todas as tarefas NLP como problemas de text-to-text
- Ideal para tarefas de Q&A e geração de texto
- Encoder-Decoder permite compreensão e geração simultâneas

#### 2. Características Técnicas
- **Parâmetros:** ~60 milhões (t5-small)
- **Treinamento:** Pre-trained no C4 dataset
- **Tokenização:** SentencePiece
- **Max tokens:** 512 (input) / 512 (output)

#### 3. Vantagens para o Projeto
- Tamanho balanceado (small) permite treinamento mais rápido
- Excelente performance em tarefas de Q&A
- Fine-tuning eficiente com poucos dados
- Suporte nativo para tarefas de geração condicional

#### 4. Alternativas Consideradas
- **BERT:** Focado em classificação, não em geração
- **GPT:** Apenas decoder, não ideal para Q&A
- **Llama:** Requer mais recursos computacionais
- **MISTRAL:** Modelo maior, mais pesado

### Especificações do Modelo

```python
Model: T5ForConditionalGeneration
Tokenizer: T5Tokenizer
Architecture: Encoder-Decoder
Parameters: ~60M (t5-small)
Framework: PyTorch + Transformers (HuggingFace)
```

---

## 🎓 Processo de Fine-tuning

### Arquitetura de Treinamento

#### Dataset Customizado

```python
class AmazonProductDataset(Dataset):
    """Dataset customizado para produtos Amazon"""

    def __init__(self, data_file, tokenizer, max_input_length=256, max_output_length=256):
        # Carrega dados do arquivo JSONL
        # Tokeniza inputs e outputs
        # Prepara labels para treinamento
```

**Características:**
- Tokenização dinâmica durante o treinamento
- Padding até comprimento máximo
- Truncamento para sequências longas
- Labels com -100 para tokens de padding (ignorados no loss)

#### Hyperparâmetros

```python
HYPERPARAMETERS = {
    'model_name': 't5-small',
    'learning_rate': 5e-5,
    'batch_size': 8,
    'epochs': 3,
    'max_input_length': 256,
    'max_output_length': 256,
    'num_beams': 4,
    'optimizer': 'AdamW',
    'scheduler': 'Linear with Warmup',
    'warmup_steps': 100,
    'gradient_clipping': 1.0
}
```

**Justificativa dos hiperparâmetros:**

| Parâmetro | Valor | Justificativa |
|-----------|-------|---------------|
| learning_rate | 5e-5 | Taxa padrão para fine-tuning de transformers |
| batch_size | 8 | Balanceamento entre velocidade e memória GPU |
| epochs | 3 | Evita overfitting, comum em fine-tuning |
| max_length | 256 | Adequado para títulos e descrições de produtos |
| num_beams | 4 | Beam search para melhor qualidade de geração |

#### Otimização

**Optimizer:** AdamW (Adam with Weight Decay)
- Regularização via weight decay
- Adaptive learning rate
- Momentum para convergência mais rápida

**Scheduler:** Linear Schedule with Warmup
- Warmup de 100 steps
- Decaimento linear até o fim do treinamento
- Evita instabilidade no início do treino

**Loss Function:** Cross-Entropy Loss
- Calculado automaticamente pelo modelo T5
- Ignora tokens de padding (-100)

#### Técnicas de Regularização

1. **Gradient Clipping:** Limita gradientes a norm máxima de 1.0
2. **Early Stopping:** Salva melhor modelo baseado em validation loss
3. **Weight Decay:** Regularização L2 no optimizer

### Processo de Treinamento

#### Fluxo de Treinamento

```
Para cada época:
    1. Modo de treinamento (model.train())
    2. Para cada batch:
        a. Forward pass
        b. Cálculo do loss
        c. Backward pass
        d. Gradient clipping
        e. Atualização dos pesos (optimizer.step())
        f. Atualização do scheduler
    3. Validação (model.eval())
    4. Cálculo do validation loss
    5. Salvar melhor modelo se val_loss melhorou
```

#### Métricas Monitoradas

- **Training Loss:** Loss médio no conjunto de treino
- **Validation Loss:** Loss médio no conjunto de validação
- **Learning Rate:** Taxa de aprendizado atual (após scheduler)

#### Checkpoints

O sistema salva dois checkpoints:
1. **Best Model:** Modelo com menor validation loss
2. **Final Model:** Modelo ao final do treinamento

```
models/finetuned_t5/
├── best_model/
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer_config.json
│   └── ...
├── final_model/
│   └── ...
└── training_history.json
```

### Código de Fine-tuning

O script `finetune_model.py` implementa:

```python
class T5FineTuner:
    def __init__(self, model_name, learning_rate)
    def prepare_dataloaders(train_file, val_file, batch_size)
    def train(train_loader, val_loader, epochs, save_dir)
    def validate(val_loader)
    def save_model(path)
```

**Principais funcionalidades:**
- Carregamento automático do modelo e tokenizer
- Detecção automática de GPU/CPU
- Progress bars com tqdm
- Logging detalhado de métricas
- Salvamento automático de checkpoints

---

## 💬 Sistema de Q&A

### Inferência com Modelo Fine-tuned

O script `inference.py` implementa um sistema completo de Q&A:

```python
class AmazonProductQA:
    """Sistema de Q&A usando modelo fine-tuned"""

    def __init__(self, model_path):
        # Carrega modelo fine-tuned

    def answer_question(self, question, max_length=256, num_beams=4):
        # Responde pergunta individual

    def batch_answer(self, questions, max_length=256):
        # Responde múltiplas perguntas em batch
```

### Funcionalidades

#### 1. Resposta Individual
```python
qa_system = AmazonProductQA("models/finetuned_t5/best_model")
answer = qa_system.answer_question("Qual é a descrição do produto: iPhone 14?")
```

#### 2. Batch Inference
```python
questions = [
    "Qual é a descrição do produto: iPhone 14?",
    "Qual é a descrição do produto: Samsung Galaxy S23?",
    ...
]
answers = qa_system.batch_answer(questions)
```

#### 3. Modo Interativo
```bash
$ python inference.py

📦 Pergunta: iPhone 14
🤖 Resposta: Smartphone Apple com tela de 6.1 polegadas, chip A15...
```

### Geração de Respostas

**Parâmetros de geração:**
```python
generation_params = {
    'max_length': 256,
    'num_beams': 4,
    'early_stopping': True,
    'temperature': 0.7,
    'do_sample': False
}
```

**Estratégia:** Beam Search
- 4 beams para explorar múltiplas possibilidades
- Early stopping quando todos os beams terminam
- Determinístico (do_sample=False) para respostas consistentes

---

## 📈 Resultados e Avaliação

### Baseline vs Fine-tuned

#### Teste Baseline (Antes do Fine-tuning)

O script `baseline_test.py` testa o modelo T5 original sem fine-tuning:

**Comportamento esperado:**
- Respostas genéricas ou irrelevantes
- Sem conhecimento sobre produtos Amazon
- Baixa correlação com descrições reais

**Exemplo:**
```
Pergunta: Qual é a descrição do produto: iPhone 14?
Baseline: iPhone 14 (resposta curta ou genérica)
```

#### Teste Fine-tuned (Após o Fine-tuning)

Após o fine-tuning, o modelo aprende:
- Estrutura de descrições de produtos Amazon
- Relação entre títulos e descrições
- Características específicas de produtos

**Exemplo:**
```
Pergunta: Qual é a descrição do produto: iPhone 14?
Fine-tuned: Smartphone Apple com tela Super Retina XDR de 6.1 polegadas,
chip A15 Bionic, sistema de câmera dupla de 12MP, bateria de longa
duração, 5G, design em alumínio...
```

### Métricas de Avaliação

#### 1. Loss
- **Training Loss:** Diminui ao longo das épocas
- **Validation Loss:** Usado para early stopping

#### 2. Similaridade com Ground Truth
Cálculo baseado em palavras em comum:
```python
similarity = len(expected_words ∩ generated_words) / len(expected_words)
```

#### 3. Avaliação Qualitativa
- Relevância da resposta
- Completude da informação
- Coerência do texto gerado

### Resultados Salvos

```
results/
├── baseline_results.json       # Resultados do modelo baseline
└── finetuned_results.json      # Resultados do modelo fine-tuned
```

**Estrutura dos resultados:**
```json
{
  "test_id": 1,
  "question": "Pergunta...",
  "expected_answer": "Resposta esperada...",
  "baseline_answer": "Resposta do baseline...",
  "finetuned_answer": "Resposta do fine-tuned...",
  "similarity_score": 0.75,
  "timestamp": "2025-09-30T..."
}
```

---

## 🚀 Como Executar

### Pré-requisitos

**Sistema:**
- Python 3.8+
- 8GB+ RAM
- GPU (opcional, mas recomendado para treinamento)

**Bibliotecas:**
```bash
pip install -r requirements.txt
```

### Opção 1: Pipeline Completo (Recomendado)

Execute todo o fluxo automaticamente:

```bash
python run_pipeline.py
```

Este script executa sequencialmente:
1. Download e análise do dataset
2. Preparação e limpeza dos dados
3. Teste baseline
4. Fine-tuning do modelo
5. Inferência e comparação

### Opção 2: Execução Manual (Passo a Passo)

#### Passo 1: Download do Dataset
```bash
python download_dataset.py
```

#### Passo 2: Preparação dos Dados
```bash
python prepare_data.py
```

#### Passo 3: Teste Baseline
```bash
python baseline_test.py
```

#### Passo 4: Fine-tuning
```bash
python finetune_model.py
```

#### Passo 5: Inferência
```bash
python inference.py
```

### Opção 3: Modo Interativo

Para testar o modelo manualmente:

```bash
python inference.py
```

Depois, digite suas perguntas no formato:
```
📦 Pergunta: Nome do produto
```

---

## 📁 Estrutura do Projeto

```
tech-challenge-3sem/
│
├── README.md                       # Instruções básicas
├── DOCUMENTACAO.md                 # Esta documentação completa
├── requirements.txt                # Dependências do projeto
│
├── download_dataset.py             # Script 1: Download e análise
├── prepare_data.py                 # Script 2: Preparação dos dados
├── baseline_test.py                # Script 3: Teste baseline
├── finetune_model.py               # Script 4: Fine-tuning
├── inference.py                    # Script 5: Inferência e Q&A
├── run_pipeline.py                 # Script master (executa tudo)
│
├── data/                           # Diretório de dados
│   ├── trn.json                    # Dataset original (após download)
│   └── processed/                  # Dados processados
│       ├── prompts.jsonl           # Dataset formatado
│       ├── train.jsonl             # Conjunto de treino
│       ├── val.jsonl               # Conjunto de validação
│       └── test.jsonl              # Conjunto de teste
│
├── models/                         # Modelos treinados
│   └── finetuned_t5/
│       ├── best_model/             # Melhor checkpoint
│       ├── final_model/            # Modelo final
│       └── training_history.json   # Histórico de treinamento
│
└── results/                        # Resultados de avaliação
    ├── baseline_results.json       # Resultados baseline
    └── finetuned_results.json      # Resultados fine-tuned
```

---

## 🔍 Detalhamento Técnico

### Parâmetros de Treinamento

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| Foundation Model | T5-small | Modelo base pré-treinado |
| Parâmetros | ~60M | Número de parâmetros treináveis |
| Learning Rate | 5e-5 | Taxa de aprendizado inicial |
| Batch Size | 8 | Tamanho do batch de treinamento |
| Épocas | 3 | Número de épocas de treinamento |
| Optimizer | AdamW | Otimizador com weight decay |
| Scheduler | Linear Warmup | 100 steps de warmup |
| Max Input Length | 256 | Comprimento máximo do input |
| Max Output Length | 256 | Comprimento máximo do output |
| Gradient Clipping | 1.0 | Norm máxima dos gradientes |
| Num Beams | 4 | Beams para beam search |
| Early Stopping | Ativado | Baseado em validation loss |

### Ajustes Específicos Realizados

#### 1. Formato de Prompt
- **Input:** `"answer: Qual é a descrição do produto: [TÍTULO]?"`
- **Output:** `"[DESCRIÇÃO]"`

Este formato foi escolhido porque:
- T5 foi pré-treinado com prefixos de tarefa
- "answer:" indica ao modelo que é uma tarefa de Q&A
- Estrutura consistente melhora o aprendizado

#### 2. Tokenização
- Padding dinâmico até max_length
- Truncamento de sequências longas
- Labels com -100 para padding (ignorados no loss)

#### 3. Data Augmentation
Embora não implementado nesta versão, possíveis melhorias incluem:
- Paráfrase de perguntas
- Variações no formato de pergunta
- Back-translation

---

## 📊 Análise de Performance

### Tempo de Execução Estimado

| Etapa | CPU | GPU (T4/V100) |
|-------|-----|---------------|
| Download Dataset | 5-10 min | 5-10 min |
| Preparação Dados | 10-15 min | 10-15 min |
| Teste Baseline | 2-5 min | 1-2 min |
| Fine-tuning (3 épocas) | 6-8 horas | 1-2 horas |
| Inferência | 1-2 min | 30-60 seg |

### Requisitos de Memória

| Componente | CPU RAM | GPU VRAM |
|------------|---------|----------|
| Dataset (50k amostras) | ~2GB | - |
| Modelo T5-small | ~500MB | ~1GB |
| Treinamento (batch=8) | ~4GB | ~4GB |
| Inferência | ~2GB | ~2GB |

**Recomendação mínima:**
- CPU: 8GB RAM
- GPU: 8GB VRAM (para treinamento eficiente)

---

## 🎯 Conclusão

Este projeto implementa um sistema completo de fine-tuning de um foundation model (T5) para responder perguntas sobre produtos Amazon. O processo inclui:

1. ✅ Download e análise do dataset AmazonTitles-1.3MM
2. ✅ Preparação e limpeza dos dados (title e content)
3. ✅ Teste do modelo base (baseline)
4. ✅ Fine-tuning com hiperparâmetros otimizados
5. ✅ Sistema de Q&A interativo
6. ✅ Comparação entre baseline e fine-tuned
7. ✅ Documentação completa do processo

### Principais Conquistas

- **Modelo funcional:** Sistema de Q&A respondendo perguntas sobre produtos
- **Pipeline automatizado:** Execução completa com um comando
- **Código documentado:** Scripts organizados e comentados
- **Resultados rastreáveis:** Métricas e checkpoints salvos
- **Modo interativo:** Interface para testes manuais

### Possíveis Melhorias Futuras

1. **Modelos maiores:** Testar T5-base ou T5-large
2. **Mais épocas:** Treinar por mais tempo com early stopping
3. **Data augmentation:** Aumentar diversidade dos dados
4. **Métricas avançadas:** BLEU, ROUGE, BERTScore
5. **Retrieval-Augmented Generation:** Combinar com busca vetorial
6. **API REST:** Deploy do modelo como serviço

---

## 👨‍💻 Autor

**Pós-Graduação em Inteligência Artificial**
Tech Challenge - Fase 3

---

## 📚 Referências

- **T5 Paper:** Raffel et al. (2020) - "Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"
- **HuggingFace Transformers:** https://huggingface.co/docs/transformers
- **PyTorch:** https://pytorch.org/docs/
- **AmazonTitles Dataset:** Provided by course instructors

---

**Data:** 2025-09-30
**Versão:** 1.0
