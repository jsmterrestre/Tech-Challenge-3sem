"""
Script para inferência com o modelo fine-tuned
Tech Challenge - Sistema de Q&A sobre Produtos Amazon
"""

import torch
from transformers import T5Tokenizer, T5ForConditionalGeneration
import json
import os
from datetime import datetime

class AmazonProductQA:
    """
    Sistema de Q&A usando modelo fine-tuned
    """
    def __init__(self, model_path):
        """
        Inicializa o sistema de Q&A

        Args:
            model_path: Caminho para o modelo fine-tuned
        """
        print(f"Carregando modelo fine-tuned de: {model_path}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Dispositivo: {self.device}")

        # Carregar tokenizer e modelo
        self.tokenizer = T5Tokenizer.from_pretrained(model_path)
        self.model = T5ForConditionalGeneration.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

        print("✓ Modelo carregado com sucesso!")

    def answer_question(self, question, max_length=256, num_beams=4):
        """
        Responde uma pergunta sobre produto

        Args:
            question: Pergunta do usuário
            max_length: Comprimento máximo da resposta
            num_beams: Número de beams para beam search

        Returns:
            Resposta gerada pelo modelo
        """
        # Preparar input (mesmo formato do treinamento)
        input_text = f"answer: {question}"

        # Tokenizar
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
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
                repetition_penalty=1.2,
                length_penalty=1.0,
                do_sample=False
            )

        # Decodificar
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        return answer

    def batch_answer(self, questions, max_length=256):
        """
        Responde múltiplas perguntas em batch

        Args:
            questions: Lista de perguntas
            max_length: Comprimento máximo das respostas

        Returns:
            Lista de respostas
        """
        # Preparar inputs
        input_texts = [f"answer: {q}" for q in questions]

        # Tokenizar
        inputs = self.tokenizer(
            input_texts,
            return_tensors="pt",
            max_length=512,
            truncation=True,
            padding=True
        ).to(self.device)

        # Gerar respostas
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_length=max_length,
                num_beams=4,
                early_stopping=True
            )

        # Decodificar
        answers = [
            self.tokenizer.decode(output, skip_special_tokens=True)
            for output in outputs
        ]

        return answers

def load_test_data(test_file, num_samples=10):
    """
    Carrega dados de teste

    Args:
        test_file: Arquivo de teste
        num_samples: Número de amostras

    Returns:
        Lista de amostras
    """
    samples = []

    if not os.path.exists(test_file):
        print(f"Arquivo {test_file} não encontrado!")
        return []

    with open(test_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= num_samples:
                break
            samples.append(json.loads(line))

    return samples

def compare_models(qa_system, samples, baseline_results_file=None):
    """
    Compara modelo fine-tuned com baseline

    Args:
        qa_system: Instância do AmazonProductQA
        samples: Amostras de teste
        baseline_results_file: Arquivo com resultados do baseline
    """
    print("\n" + "="*70)
    print("COMPARAÇÃO: MODELO FINE-TUNED vs BASELINE")
    print("="*70)

    results = []

    # Carregar resultados do baseline se disponível
    baseline_results = {}
    if baseline_results_file and os.path.exists(baseline_results_file):
        with open(baseline_results_file, 'r', encoding='utf-8') as f:
            baseline_data = json.load(f)
            for item in baseline_data:
                baseline_results[item['question']] = item['generated_answer']

    for i, sample in enumerate(samples, 1):
        print(f"\n{'='*70}")
        print(f"Teste {i}/{len(samples)}")
        print(f"{'='*70}")

        question = sample.get('input', '')
        expected_answer = sample.get('output', '')

        print(f"\nPergunta:")
        print(f"  {question}")

        print(f"\nResposta Esperada (Ground Truth):")
        expected_display = expected_answer[:150] + "..." if len(expected_answer) > 150 else expected_answer
        print(f"  {expected_display}")

        # Resposta do baseline (se disponível)
        if question in baseline_results:
            print(f"\nResposta do BASELINE (antes do fine-tuning):")
            print(f"  {baseline_results[question]}")

        # Resposta do modelo fine-tuned
        finetuned_answer = qa_system.answer_question(question)

        print(f"\nResposta do FINE-TUNED (depois do treinamento):")
        print(f"  {finetuned_answer}")

        # Análise
        print(f"\n{'─'*70}")
        print("ANÁLISE:")

        # Calcular similaridade simples (palavras em comum)
        expected_words = set(expected_answer.lower().split())
        finetuned_words = set(finetuned_answer.lower().split())

        overlap = len(expected_words & finetuned_words)
        similarity = overlap / len(expected_words) if expected_words else 0

        print(f"  Palavras em comum: {overlap}/{len(expected_words)} ({similarity*100:.1f}%)")

        # Armazenar resultado
        result = {
            "test_id": i,
            "question": question,
            "expected_answer": expected_answer,
            "finetuned_answer": finetuned_answer,
            "baseline_answer": baseline_results.get(question, "N/A"),
            "word_overlap": overlap,
            "similarity_score": similarity,
            "timestamp": datetime.now().isoformat()
        }
        results.append(result)

    return results

def interactive_mode(qa_system):
    """
    Modo interativo para fazer perguntas

    Args:
        qa_system: Instância do AmazonProductQA
    """
    print("\n" + "="*70)
    print("MODO INTERATIVO")
    print("="*70)
    print("\nFaça perguntas sobre produtos Amazon!")
    print("(Digite 'sair' ou 'quit' para encerrar)\n")

    while True:
        # Input do usuário
        question = input("\n📦 Pergunta: ").strip()

        if question.lower() in ['sair', 'quit', 'exit', 'q']:
            print("\n👋 Encerrando...")
            break

        if not question:
            continue

        # Adicionar formato padrão se necessário
        if not question.startswith("Qual é a descrição do produto:"):
            question = f"Qual é a descrição do produto: {question}?"

        # Gerar resposta
        print("\n🤖 Resposta:")
        answer = qa_system.answer_question(question)
        print(f"   {answer}\n")

def save_results(results, output_file="results/finetuned_results.json"):
    """
    Salva resultados dos testes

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
    print("INFERÊNCIA COM MODELO FINE-TUNED")
    print("="*70)

    # Caminho do modelo
    MODEL_PATH = "models/finetuned_t5/best_model"

    # Verificar se modelo existe
    if not os.path.exists(MODEL_PATH):
        print(f"\nERRO: Modelo não encontrado em {MODEL_PATH}")
        print("Execute primeiro: python finetune_model.py")
        exit(1)

    # Inicializar sistema de Q&A
    qa_system = AmazonProductQA(MODEL_PATH)

    # Carregar amostras de teste
    print("\nCarregando amostras de teste...")
    test_file = "data/processed/test.jsonl"
    samples = load_test_data(test_file, num_samples=10)

    if samples:
        print(f"Total de amostras: {len(samples)}")

        # Comparar com baseline
        baseline_file = "results/baseline_results.json"
        results = compare_models(qa_system, samples, baseline_file)

        # Salvar resultados
        save_results(results)

        # Estatísticas
        avg_similarity = sum(r['similarity_score'] for r in results) / len(results)
        print("\n" + "="*70)
        print("ESTATÍSTICAS GERAIS")
        print("="*70)
        print(f"Similaridade média com ground truth: {avg_similarity*100:.2f}%")
    else:
        print("Nenhuma amostra de teste encontrada.")

    # Modo interativo
    print("\n" + "="*70)
    interactive_mode(qa_system)

    print("\n✓ Inferência concluída!")
