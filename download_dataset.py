"""
Script para download do dataset AmazonTitles-1.3MM
Tech Challenge - Fine-tuning Foundation Model
"""

import gdown
import os
import json
import pandas as pd

def download_dataset():
    """
    Faz o download do dataset AmazonTitles-1.3MM do Google Drive
    """
    print("Iniciando download do dataset AmazonTitles-1.3MM...")

    # URL do Google Drive fornecida no enunciado
    url = "https://drive.google.com/uc?id=12zH4mL2RX8iSvH0VCNnd3QxO4DzuHWnK"
    output = "AmazonTitles-1.3MM.zip"

    # Download do arquivo
    gdown.download(url, output, quiet=False)

    print(f"Dataset baixado: {output}")

    # Extrair arquivo
    import zipfile
    print("Extraindo arquivos...")
    with zipfile.ZipFile(output, 'r') as zip_ref:
        zip_ref.extractall("data")

    print("Dataset extraído com sucesso em ./data/")

    # Limpar arquivo zip
    os.remove(output)
    print("Arquivo zip removido.")

    return "data"

def extract_gz_file(gz_file, output_file):
    """
    Extrai arquivo .gz
    """
    import gzip
    import shutil

    print(f"Extraindo {gz_file}...")
    with gzip.open(gz_file, 'rb') as f_in:
        with open(output_file, 'wb') as f_out:
            shutil.copyfileobj(f_in, f_out)
    print(f"✓ Extraído para {output_file}")

def analyze_dataset(data_path):
    """
    Analisa o arquivo trn.json do dataset
    """
    print("\n=== Análise do Dataset ===")

    # Procurar arquivo trn.json ou trn.json.gz
    trn_file = os.path.join(data_path, "trn.json")
    trn_gz = os.path.join(data_path, "LF-Amazon-1.3M", "trn.json.gz")

    # Se arquivo .gz existe, extrair
    if os.path.exists(trn_gz) and not os.path.exists(trn_file):
        extract_gz_file(trn_gz, trn_file)

    if not os.path.exists(trn_file):
        print(f"Arquivo trn.json não encontrado em {trn_file}")
        return

    # Carregar primeiras linhas para análise
    print(f"\nCarregando {trn_file}...")

    samples = []
    with open(trn_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 10:  # Analisar apenas 10 primeiras linhas
                break
            samples.append(json.loads(line))

    print(f"\nTotal de amostras analisadas: {len(samples)}")

    # Verificar estrutura
    if samples:
        print("\nEstrutura da primeira amostra:")
        print(json.dumps(samples[0], indent=2, ensure_ascii=False))

        print("\nColunas disponíveis:")
        print(list(samples[0].keys()))

        # Estatísticas básicas
        print("\n=== Estatísticas Básicas ===")

        # Contar total de linhas
        total_lines = 0
        with open(trn_file, 'r', encoding='utf-8') as f:
            for line in f:
                total_lines += 1

        print(f"Total de registros no dataset: {total_lines:,}")

        # Análise de comprimento de textos
        title_lengths = [len(sample.get('title', '')) for sample in samples]
        content_lengths = [len(sample.get('content', '')) for sample in samples]

        print(f"\nComprimento médio dos títulos: {sum(title_lengths)/len(title_lengths):.2f} caracteres")
        print(f"Comprimento médio das descrições: {sum(content_lengths)/len(content_lengths):.2f} caracteres")

        # Verificar campos vazios
        empty_titles = sum(1 for s in samples if not s.get('title', '').strip())
        empty_contents = sum(1 for s in samples if not s.get('content', '').strip())

        print(f"\nTítulos vazios nas amostras: {empty_titles}/{len(samples)}")
        print(f"Descrições vazias nas amostras: {empty_contents}/{len(samples)}")

if __name__ == "__main__":
    # Criar diretório data se não existir
    os.makedirs("data", exist_ok=True)

    # Verificar se já existe o arquivo
    if os.path.exists("data/trn.json"):
        print("Dataset já existe. Pulando download...")
        data_path = "data"
    else:
        data_path = download_dataset()

    # Analisar dataset
    analyze_dataset(data_path)

    print("\n✓ Download e análise concluídos!")
