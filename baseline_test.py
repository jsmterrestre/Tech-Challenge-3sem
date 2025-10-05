"""
Script para testar modelo base (baseline) antes do fine-tuning
Tech Challenge - Fine-tuning Foundation Model
"""

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import json
import os
from datetime import datetime

class BaselineModel:
    def __init__(self, model_name="t5-small"):
        """
        Inicializa o modelo base

        Args:
            model_name: Nome do modelo (t5-small, t5-base, etc.)
        """
        print(f"Carregando modelo base: {model_name}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Dispositivo: {self.device}")

        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        print("✓ Modelo carregado com sucesso!")

    def generate_answer(self, question, max_length=150):
        """
        Gera resposta para uma pergunta usando o modelo base

        Args:
            question: Pergunta do usuário
            max_length: Comprimento máximo da resposta

        Returns:
            Resposta gerada pelo modelo
        """
        # Preparar input
        input_text = f"answer: {question}"
        input_ids = self.tokenizer.encode(
            input_text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        ).to(self.device)

        # Gerar resposta
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_length=max_length,
                num_beams=4,
                early_stopping=True,
                temperature=0.7
            )

        # Decodificar resposta
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return answer

def load_test_samples(test_file, num_samples=5):
    """
    Carrega amostras de teste

    Args:
        test_file: Arquivo com dados de teste
        num_samples: Número de amostras para testar

    Returns:
        Lista de amostras
    """
    samples = []

    if not os.path.exists(test_file):
        print(f"AVISO: Arquivo {test_file} não encontrado!")
        return []

    with open(test_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            samples.append(json.loads(line))

    return samples

def run_baseline_tests(model, samples):
    """
    Executa testes com o modelo base

    Args:
        model: Instância do BaselineModel
        samples: Lista de amostras para testar

    Returns:
        Resultados dos testes
    """
    print("\n" + "="*70)
    print("TESTES DO MODELO BASE (BASELINE)")
    print("="*70)

    results = []

    for i, sample in enumerate(samples, 1):
        print(f"\n--- Teste {i}/{len(samples)} ---")

        # Pergunta
        question = sample.get('input', '')
        expected_answer = sample.get('output', '')

        print(f"\nPergunta: {question}")
        print(f"\nResposta Esperada (Ground Truth):")
        print(f"{expected_answer[:200]}..." if len(expected_answer) > 200 else expected_answer)

        # Gerar resposta com modelo base
        generated_answer = model.generate_answer(question)

        print(f"\nResposta do Modelo Base:")
        print(generated_answer)

        # Armazenar resultado
        result = {
            "test_id": i,
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,
            "timestamp": datetime.now().isoformat()
        }
        results.append(result)

        print("-" * 70)

    return results

def save_baseline_results(results, output_file="results/baseline_results.json"):
    """
    Salva resultados dos testes baseline

    Args:
        results: Lista de resultados
        output_file: Arquivo de saída
    """
    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n✓ Resultados salvos em: {output_file}")

if __name__ == "__main__":
    print("="*70)
    print("TESTE DE BASELINE - Modelo Base SEM Fine-tuning")
    print("="*70)

    # Verificar disponibilidade de GPU
    if torch.cuda.is_available():
        print(f"GPU disponível: {torch.cuda.get_device_name(0)}")
        print(f"Memória GPU: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    else:
        print("Executando em CPU (pode ser mais lento)")

    # Inicializar modelo base
    baseline_model = BaselineModel(model_name="t5-small")

    # Carregar amostras de teste
    print("\nCarregando amostras de teste...")

    # Tentar carregar do arquivo processado
    test_file = "data/processed/test.jsonl"
    samples = load_test_samples(test_file, num_samples=5)

    # Se não houver arquivo processado, criar exemplos manuais
    if not samples:
        print("Criando exemplos de teste manuais...")
        samples = [
            {
                "input": "Qual é a descrição do produto: Smartphone Samsung Galaxy?",
                "output": "Smartphone com tela AMOLED, câmera de 64MP, bateria de 5000mAh"
            },
            {
                "input": "Qual é a descrição do produto: Notebook Dell Inspiron?",
                "output": "Notebook com processador Intel i7, 16GB RAM, SSD 512GB"
            },
            {
                "input": "Qual é a descrição do produto: Headphone Sony WH-1000XM4?",
                "output": "Headphone com cancelamento de ruído, Bluetooth, bateria de 30 horas"
            }
        ]

    print(f"Total de amostras para teste: {len(samples)}")

    # Executar testes baseline
    results = run_baseline_tests(baseline_model, samples)

    # Salvar resultados
    save_baseline_results(results)

    print("\n" + "="*70)
    print("ANÁLISE:")
    print("="*70)
    print("""
O modelo base (T5-small) foi treinado em tarefas gerais de linguagem,
mas NÃO tem conhecimento específico sobre produtos da Amazon.

Você pode notar que:
1. As respostas são genéricas ou não relacionadas ao contexto
2. O modelo não conhece os produtos específicos do dataset
3. Não há informações detalhadas sobre títulos/descrições

Após o fine-tuning, o modelo aprenderá:
1. A estrutura dos produtos Amazon
2. Como relacionar títulos com descrições
3. Gerar respostas mais precisas e contextualizadas
    """)

    print("\n✓ Teste de baseline concluído!")
    print(f"✓ Resultados salvos em: results/baseline_results.json")
