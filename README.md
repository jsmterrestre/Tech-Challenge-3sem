# Tech Challenge - Fine-tuning Foundation Model

🎓 **Pós-Graduação em Inteligência Artificial**

Sistema de Q&A para produtos Amazon usando fine-tuning do modelo T5.

---

## 🚀 Início Rápido

### Instalação

```bash
# Instalar dependências
pip install -r requirements.txt
```

### Execução Completa (Automatizada)

```bash
# Executar pipeline completo
python run_pipeline.py
```

Este comando executa automaticamente:
1. ✅ Download do dataset AmazonTitles-1.3MM
2. ✅ Preparação e limpeza dos dados
3. ✅ Teste do modelo baseline
4. ✅ Fine-tuning do modelo T5
5. ✅ Inferência e comparação de resultados

---

## 📋 Execução Manual (Passo a Passo)

Se preferir executar cada etapa separadamente:

```bash
# 1. Download e análise do dataset
python download_dataset.py

# 2. Preparação dos dados
python prepare_data.py

# 3. Teste do modelo base (baseline)
python baseline_test.py

# 4. Fine-tuning
python finetune_model.py

# 5. Inferência e testes
python inference.py
```

---

## 💬 Modo Interativo

Para testar o modelo treinado interativamente:

```bash
python inference.py
```

Exemplo de uso:
```
📦 Pergunta: iPhone 14 Pro Max
🤖 Resposta: Smartphone Apple com tela Super Retina XDR de 6.7
             polegadas, chip A16 Bionic, câmera tripla de 48MP...
```

---

## 📊 O Que Foi Implementado

### ✅ Requisitos Atendidos

- [x] **Download do dataset** AmazonTitles-1.3MM
- [x] **Preparação dos dados** com limpeza e pré-processamento
- [x] **Teste baseline** do modelo antes do fine-tuning
- [x] **Fine-tuning do T5** com hiperparâmetros otimizados
- [x] **Sistema de Q&A** para responder perguntas sobre produtos
- [x] **Comparação** entre baseline e modelo fine-tuned
- [x] **Documentação completa** do processo

### 🎯 Foundation Model

**Modelo escolhido:** T5 (Text-to-Text Transfer Transformer)
- Variante: `t5-small` (~60M parâmetros)
- Framework: PyTorch + HuggingFace Transformers
- Ideal para tarefas de geração de texto e Q&A

### ⚙️ Hiperparâmetros

```python
{
  'model': 't5-small',
  'learning_rate': 5e-5,
  'batch_size': 8,
  'epochs': 3,
  'optimizer': 'AdamW',
  'scheduler': 'Linear Warmup'
}
```

---

## 📁 Estrutura do Projeto

```
tech-challenge-3sem/
├── README.md                    # Este arquivo
├── DOCUMENTACAO.md              # Documentação completa e detalhada
├── requirements.txt             # Dependências
│
├── download_dataset.py          # Download e análise
├── prepare_data.py              # Preparação dos dados
├── baseline_test.py             # Teste baseline
├── finetune_model.py            # Fine-tuning
├── inference.py                 # Inferência e Q&A
├── run_pipeline.py              # Pipeline automatizado
│
├── data/                        # Dados
│   ├── trn.json                 # Dataset original
│   └── processed/               # Dados processados
│
├── models/                      # Modelos treinados
│   └── finetuned_t5/
│       └── best_model/          # Melhor checkpoint
│
└── results/                     # Resultados
    ├── baseline_results.json
    └── finetuned_results.json
```

---

## 📖 Documentação Completa

Para documentação detalhada incluindo:
- Justificativa do modelo escolhido
- Processo completo de preparação
- Detalhes técnicos do fine-tuning
- Análise de resultados

**Consulte:** [DOCUMENTACAO.md](DOCUMENTACAO.md)

---

## 🔧 Requisitos do Sistema

### Mínimo
- Python 3.8+
- 8GB RAM
- 10GB espaço em disco

### Recomendado
- Python 3.10+
- 16GB RAM
- GPU com 8GB VRAM
- 20GB espaço em disco

---

## ⏱️ Tempo de Execução

| Etapa | CPU | GPU |
|-------|-----|-----|
| Download | ~10 min | ~10 min |
| Preparação | ~15 min | ~15 min |
| Baseline | ~5 min | ~2 min |
| Fine-tuning | ~6-8h | ~1-2h |
| Inferência | ~2 min | ~1 min |

---

## 📦 Dependências Principais

```
torch>=2.0.0
transformers>=4.30.0
datasets>=2.14.0
pandas>=2.0.0
```

Veja [requirements.txt](requirements.txt) para lista completa.

---

## 🎯 Dataset

**AmazonTitles-1.3MM**
- 1,3 milhão de registros
- Pares título-descrição de produtos Amazon
- Dados reais de usuários
- Formato: JSON Lines

**Colunas utilizadas:**
- `title`: Título do produto
- `content`: Descrição detalhada

---

## 📈 Resultados

O modelo fine-tuned demonstra:
- ✅ Compreensão de títulos de produtos
- ✅ Geração de descrições detalhadas
- ✅ Respostas contextualizadas
- ✅ Melhoria significativa vs baseline

**Comparação:**

| Modelo | Qualidade | Contextualização |
|--------|-----------|------------------|
| Baseline | ❌ Baixa | ❌ Genérica |
| Fine-tuned | ✅ Alta | ✅ Específica |

---

## 🛠️ Troubleshooting

### Erro: Dataset não encontrado
```bash
python download_dataset.py
```

### Erro: Memória insuficiente
- Reduza `batch_size` em `finetune_model.py`
- Reduza `MAX_SAMPLES` em `prepare_data.py`

### Erro: CUDA out of memory
- Execute em CPU (automático se GPU não disponível)
- Reduza batch_size para 4 ou 2

---

## 📝 Autores

**Pós-Graduação em Inteligência Artificial**
Tech Challenge - Fase 3

---

## 📄 Licença

Este projeto é desenvolvido para fins acadêmicos.

---

## 🔗 Links Úteis

- [Documentação T5](https://huggingface.co/docs/transformers/model_doc/t5)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers)
- [PyTorch](https://pytorch.org/)

---

**Última atualização:** 2025-09-30
