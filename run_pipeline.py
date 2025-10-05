"""
Script principal para executar o pipeline completo do Tech Challenge
Tech Challenge - Fine-tuning Foundation Model
"""

import os
import sys
import subprocess
from datetime import datetime

def print_header(title):
    """Imprime cabeçalho formatado"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70 + "\n")

def run_command(command, description):
    """
    Executa um comando e trata erros

    Args:
        command: Comando a ser executado
        description: Descrição da etapa

    Returns:
        True se sucesso, False caso contrário
    """
    print_header(description)
    print(f"Comando: python {command}\n")

    try:
        result = subprocess.run(
            [sys.executable, command],
            check=True,
            capture_output=False,
            text=True
        )
        print(f"\n✓ {description} concluída com sucesso!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Erro ao executar {description}")
        print(f"Código de saída: {e.returncode}")
        return False
    except FileNotFoundError:
        print(f"\n✗ Arquivo não encontrado: {command}")
        return False

def check_prerequisites():
    """Verifica pré-requisitos"""
    print_header("VERIFICANDO PRÉ-REQUISITOS")

    # Verificar Python
    print(f"Python: {sys.version}")

    # Verificar pacotes essenciais
    required_packages = ['torch', 'transformers', 'pandas']
    missing_packages = []

    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} instalado")
        except ImportError:
            print(f"✗ {package} NÃO instalado")
            missing_packages.append(package)

    if missing_packages:
        print("\n⚠️  Pacotes faltando!")
        print("Execute: pip install -r requirements.txt")
        return False

    return True

def main():
    """Executa o pipeline completo"""
    print("="*70)
    print("  TECH CHALLENGE - PIPELINE COMPLETO")
    print("  Fine-tuning Foundation Model")
    print("="*70)
    print(f"\nInício: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # Verificar pré-requisitos
    if not check_prerequisites():
        print("\n⚠️  Por favor, instale os pacotes necessários primeiro.")
        return

    # Pipeline de execução
    steps = [
        ("download_dataset.py", "ETAPA 1: Download e Análise do Dataset"),
        ("prepare_data.py", "ETAPA 2: Preparação e Limpeza dos Dados"),
        ("baseline_test.py", "ETAPA 3: Teste do Modelo Baseline"),
        ("finetune_model.py", "ETAPA 4: Fine-tuning do Modelo"),
        ("inference.py", "ETAPA 5: Inferência e Comparação")
    ]

    # Executar etapas
    for i, (script, description) in enumerate(steps, 1):
        print(f"\n{'─'*70}")
        print(f"Progresso: {i}/{len(steps)}")

        success = run_command(script, description)

        if not success:
            print(f"\n⚠️  Pipeline interrompido na etapa {i}")
            print(f"Você pode continuar manualmente executando: python {script}")
            return

    # Sucesso
    print("\n" + "="*70)
    print("  ✓ PIPELINE CONCLUÍDO COM SUCESSO!")
    print("="*70)
    print(f"\nFim: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\n📁 Arquivos gerados:")
    print("  - data/processed/train.jsonl")
    print("  - data/processed/val.jsonl")
    print("  - data/processed/test.jsonl")
    print("  - models/finetuned_t5/best_model/")
    print("  - results/baseline_results.json")
    print("  - results/finetuned_results.json")

    print("\n📊 Para testar o modelo interativamente:")
    print("  python inference.py")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Pipeline interrompido pelo usuário")
    except Exception as e:
        print(f"\n✗ Erro inesperado: {e}")
        import traceback
        traceback.print_exc()
