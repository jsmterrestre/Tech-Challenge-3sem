"""
Script para preparação e limpeza dos dados do dataset AmazonTitles-1.3MM
Tech Challenge - Fine-tuning Foundation Model
"""

import json
import pandas as pd
import os
from tqdm import tqdm
import re

def clean_text(text):
    """
    Limpa e normaliza texto
    """
    if not isinstance(text, str):
        return ""

    # Decodificar entidades HTML
    import html
    text = html.unescape(text)

    # Remover tags HTML
    text = re.sub(r'<[^>]+>', '', text)

    # Remover caracteres especiais em excesso
    text = re.sub(r'\s+', ' ', text)  # Múltiplos espaços
    text = text.strip()

    return text

def load_and_clean_dataset(input_file, max_samples=None):
    """
    Carrega e limpa o dataset trn.json

    Args:
        input_file: Caminho para o arquivo trn.json
        max_samples: Número máximo de amostras (None para todas)

    Returns:
        DataFrame com dados limpos
    """
    print(f"Carregando dados de {input_file}...")

    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(tqdm(f, desc="Carregando linhas")):
            if max_samples and i >= max_samples:
                break

            try:
                record = json.loads(line)
                data.append(record)
            except json.JSONDecodeError:
                print(f"Erro ao decodificar linha {i}")
                continue

    print(f"Total de registros carregados: {len(data):,}")

    # Converter para DataFrame
    df = pd.DataFrame(data)

    print("\n=== Informações do Dataset Original ===")
    print(f"Shape: {df.shape}")
    print(f"Colunas: {df.columns.tolist()}")

    # Focar nas colunas 'title' e 'content'
    if 'title' not in df.columns or 'content' not in df.columns:
        print("ERRO: Colunas 'title' e 'content' não encontradas!")
        return None

    # Selecionar apenas colunas necessárias
    df = df[['title', 'content']].copy()

    print("\n=== Limpeza dos Dados ===")

    # Remover linhas com valores nulos
    initial_count = len(df)
    df = df.dropna()
    print(f"Removidas {initial_count - len(df)} linhas com valores nulos")

    # Limpar textos
    print("Limpando títulos...")
    df['title'] = df['title'].apply(clean_text)

    print("Limpando descrições...")
    df['content'] = df['content'].apply(clean_text)

    # Remover linhas com title ou content vazios
    initial_count = len(df)
    df = df[(df['title'].str.len() > 0) & (df['content'].str.len() > 0)]
    print(f"Removidas {initial_count - len(df)} linhas com textos vazios")

    # Remover duplicatas
    initial_count = len(df)
    df = df.drop_duplicates(subset=['title'])
    print(f"Removidas {initial_count - len(df)} duplicatas baseadas no título")

    print(f"\n=== Dataset Limpo ===")
    print(f"Total de registros após limpeza: {len(df):,}")

    # Estatísticas
    print("\n=== Estatísticas ===")
    print(f"Comprimento médio dos títulos: {df['title'].str.len().mean():.2f} caracteres")
    print(f"Comprimento médio das descrições: {df['content'].str.len().mean():.2f} caracteres")
    print(f"Título mais curto: {df['title'].str.len().min()} caracteres")
    print(f"Título mais longo: {df['title'].str.len().max()} caracteres")
    print(f"Descrição mais curta: {df['content'].str.len().min()} caracteres")
    print(f"Descrição mais longa: {df['content'].str.len().max()} caracteres")

    return df

def create_prompts_for_finetuning(df, output_file):
    """
    Cria prompts formatados para fine-tuning

    Formato:
    - Entrada: "Qual é a descrição do produto: [TITLE]"
    - Saída: [CONTENT]
    """
    print("\n=== Criando Prompts para Fine-tuning ===")

    prompts = []

    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Criando prompts"):
        prompt = {
            "input": f"Qual é a descrição do produto: {row['title']}?",
            "output": row['content'],
            "title": row['title']
        }
        prompts.append(prompt)

    # Salvar em formato JSONL (uma linha por registro)
    print(f"Salvando prompts em {output_file}...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for prompt in prompts:
            f.write(json.dumps(prompt, ensure_ascii=False) + '\n')

    print(f"✓ {len(prompts):,} prompts salvos com sucesso!")

    return prompts

def split_dataset(input_file, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    Divide dataset em treino, validação e teste
    """
    print("\n=== Dividindo Dataset ===")

    # Carregar dados
    data = []
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line))

    df = pd.DataFrame(data)

    # Embaralhar
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Calcular índices de divisão
    n = len(df)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_df = df[:train_end]
    val_df = df[train_end:val_end]
    test_df = df[val_end:]

    print(f"Treino: {len(train_df):,} amostras ({len(train_df)/n*100:.1f}%)")
    print(f"Validação: {len(val_df):,} amostras ({len(val_df)/n*100:.1f}%)")
    print(f"Teste: {len(test_df):,} amostras ({len(test_df)/n*100:.1f}%)")

    # Salvar splits
    os.makedirs("data/processed", exist_ok=True)

    train_df.to_json("data/processed/train.jsonl", orient='records', lines=True, force_ascii=False)
    val_df.to_json("data/processed/val.jsonl", orient='records', lines=True, force_ascii=False)
    test_df.to_json("data/processed/test.jsonl", orient='records', lines=True, force_ascii=False)

    print("\n✓ Datasets divididos e salvos em data/processed/")

    return train_df, val_df, test_df

if __name__ == "__main__":
    # Parâmetros
    INPUT_FILE = "data/trn.json"
    OUTPUT_FILE = "data/processed/prompts.jsonl"
    MAX_SAMPLES = 50000  # Ajuste conforme necessário (None para todas)

    # Verificar se arquivo existe
    if not os.path.exists(INPUT_FILE):
        print(f"ERRO: Arquivo {INPUT_FILE} não encontrado!")
        print("Execute primeiro: python download_dataset.py")
        exit(1)

    # Criar diretório de saída
    os.makedirs("data/processed", exist_ok=True)

    # Carregar e limpar dados
    df_clean = load_and_clean_dataset(INPUT_FILE, max_samples=MAX_SAMPLES)

    if df_clean is None:
        print("Erro ao processar dataset!")
        exit(1)

    # Criar prompts
    prompts = create_prompts_for_finetuning(df_clean, OUTPUT_FILE)

    # Dividir dataset
    train_df, val_df, test_df = split_dataset(OUTPUT_FILE)

    print("\n" + "="*50)
    print("✓ Preparação de dados concluída com sucesso!")
    print("="*50)

    # Mostrar exemplos
    print("\n=== Exemplos de Prompts ===")
    with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 3:
                break
            example = json.loads(line)
            print(f"\nExemplo {i+1}:")
            print(f"Input: {example['input']}")
            print(f"Output: {example['output'][:100]}...")
