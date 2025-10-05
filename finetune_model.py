"""
Script para Fine-tuning do modelo T5 no dataset AmazonTitles-1.3MM
Tech Challenge - Fine-tuning Foundation Model
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    T5Tokenizer,
    T5ForConditionalGeneration,
    get_linear_schedule_with_warmup
)
import json
import os
from tqdm import tqdm
import numpy as np
from datetime import datetime

class AmazonProductDataset(Dataset):
    """
    Dataset customizado para produtos Amazon
    """
    def __init__(self, data_file, tokenizer, max_input_length=256, max_output_length=256):
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_output_length = max_output_length

        # Carregar dados
        self.data = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # Preparar input e output
        input_text = f"answer: {item['input']}"
        output_text = item['output']

        # Tokenizar input
        input_encoding = self.tokenizer(
            input_text,
            max_length=self.max_input_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Tokenizar output
        output_encoding = self.tokenizer(
            output_text,
            max_length=self.max_output_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Labels (substituir padding token por -100 para ignorar no loss)
        labels = output_encoding['input_ids'].squeeze()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': input_encoding['input_ids'].squeeze(),
            'attention_mask': input_encoding['attention_mask'].squeeze(),
            'labels': labels
        }

class T5FineTuner:
    """
    Classe para gerenciar o fine-tuning do T5
    """
    def __init__(self, model_name="t5-small", learning_rate=5e-5):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Dispositivo: {self.device}")

        # Carregar tokenizer e modelo
        print(f"Carregando modelo: {model_name}")
        self.tokenizer = T5Tokenizer.from_pretrained(model_name)
        self.model = T5ForConditionalGeneration.from_pretrained(model_name)
        self.model.to(self.device)

        self.learning_rate = learning_rate

        print("✓ Modelo carregado!")

    def prepare_dataloaders(self, train_file, val_file, batch_size=8):
        """
        Prepara dataloaders para treino e validação
        """
        print("\nPreparando datasets...")

        # Criar datasets
        train_dataset = AmazonProductDataset(train_file, self.tokenizer)
        val_dataset = AmazonProductDataset(val_file, self.tokenizer)

        print(f"Amostras de treino: {len(train_dataset):,}")
        print(f"Amostras de validação: {len(val_dataset):,}")

        # Criar dataloaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        return train_loader, val_loader

    def train(self, train_loader, val_loader, epochs=3, save_dir="models"):
        """
        Executa o treinamento do modelo

        Args:
            train_loader: DataLoader de treino
            val_loader: DataLoader de validação
            epochs: Número de épocas
            save_dir: Diretório para salvar modelo
        """
        print("\n" + "="*70)
        print("INICIANDO FINE-TUNING")
        print("="*70)

        # Criar diretório de modelos
        os.makedirs(save_dir, exist_ok=True)

        # Configurar otimizador
        optimizer = AdamW(self.model.parameters(), lr=self.learning_rate)

        # Scheduler
        total_steps = len(train_loader) * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=100,
            num_training_steps=total_steps
        )

        # Histórico de treinamento
        history = {
            'train_loss': [],
            'val_loss': [],
            'epochs': [],
            'learning_rates': []
        }

        best_val_loss = float('inf')

        # Loop de treinamento
        for epoch in range(epochs):
            print(f"\n{'='*70}")
            print(f"Época {epoch + 1}/{epochs}")
            print(f"{'='*70}")

            # Treino
            self.model.train()
            train_loss = 0
            train_steps = 0

            progress_bar = tqdm(train_loader, desc=f"Treino Época {epoch+1}")

            for batch in progress_bar:
                # Mover batch para device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                loss = outputs.loss

                # Backward pass
                optimizer.zero_grad()
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                optimizer.step()
                scheduler.step()

                # Atualizar métricas
                train_loss += loss.item()
                train_steps += 1

                # Atualizar progress bar
                progress_bar.set_postfix({'loss': f'{loss.item():.4f}'})

            # Loss médio de treino
            avg_train_loss = train_loss / train_steps

            # Validação
            avg_val_loss = self.validate(val_loader)

            # Salvar histórico
            history['train_loss'].append(avg_train_loss)
            history['val_loss'].append(avg_val_loss)
            history['epochs'].append(epoch + 1)
            history['learning_rates'].append(scheduler.get_last_lr()[0])

            # Print resultados da época
            print(f"\nResultados da Época {epoch + 1}:")
            print(f"  Train Loss: {avg_train_loss:.4f}")
            print(f"  Val Loss:   {avg_val_loss:.4f}")
            print(f"  Learning Rate: {scheduler.get_last_lr()[0]:.6f}")

            # Salvar melhor modelo
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                checkpoint_path = os.path.join(save_dir, "best_model")
                self.save_model(checkpoint_path)
                print(f"  ✓ Melhor modelo salvo! (Val Loss: {best_val_loss:.4f})")

        # Salvar modelo final
        final_path = os.path.join(save_dir, "final_model")
        self.save_model(final_path)
        print(f"\n✓ Modelo final salvo em: {final_path}")

        # Salvar histórico
        history_path = os.path.join(save_dir, "training_history.json")
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        print(f"✓ Histórico salvo em: {history_path}")

        return history

    def validate(self, val_loader):
        """
        Valida o modelo

        Args:
            val_loader: DataLoader de validação

        Returns:
            Loss médio de validação
        """
        self.model.eval()
        val_loss = 0
        val_steps = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validação"):
                # Mover batch para device
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['labels'].to(self.device)

                # Forward pass
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels
                )

                val_loss += outputs.loss.item()
                val_steps += 1

        return val_loss / val_steps

    def save_model(self, path):
        """
        Salva modelo e tokenizer

        Args:
            path: Caminho para salvar
        """
        os.makedirs(path, exist_ok=True)
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

if __name__ == "__main__":
    print("="*70)
    print("FINE-TUNING DO MODELO T5 - AMAZON PRODUCTS")
    print("="*70)

    # Parâmetros de treinamento
    PARAMS = {
        'model_name': 't5-small',
        'learning_rate': 5e-5,
        'batch_size': 4,  # Reduzido para RTX 4050 (6GB VRAM)
        'epochs': 3,
        'train_file': 'data/processed/train.jsonl',
        'val_file': 'data/processed/val.jsonl',
        'save_dir': 'models/finetuned_t5'
    }

    print("\nParâmetros de Treinamento:")
    for key, value in PARAMS.items():
        print(f"  {key}: {value}")

    # Verificar arquivos
    if not os.path.exists(PARAMS['train_file']):
        print(f"\nERRO: {PARAMS['train_file']} não encontrado!")
        print("Execute primeiro: python prepare_data.py")
        exit(1)

    # Inicializar fine-tuner
    finetuner = T5FineTuner(
        model_name=PARAMS['model_name'],
        learning_rate=PARAMS['learning_rate']
    )

    # Preparar dataloaders
    train_loader, val_loader = finetuner.prepare_dataloaders(
        PARAMS['train_file'],
        PARAMS['val_file'],
        batch_size=PARAMS['batch_size']
    )

    # Treinar modelo
    print(f"\nIniciando treinamento às {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    history = finetuner.train(
        train_loader,
        val_loader,
        epochs=PARAMS['epochs'],
        save_dir=PARAMS['save_dir']
    )

    print("\n" + "="*70)
    print("FINE-TUNING CONCLUÍDO!")
    print("="*70)

    print("\nResumo do Treinamento:")
    print(f"  Épocas: {PARAMS['epochs']}")
    print(f"  Train Loss Final: {history['train_loss'][-1]:.4f}")
    print(f"  Val Loss Final: {history['val_loss'][-1]:.4f}")
    print(f"  Melhor Val Loss: {min(history['val_loss']):.4f}")

    print(f"\n✓ Modelo salvo em: {PARAMS['save_dir']}/best_model")
    print(f"✓ Execute 'python inference.py' para testar o modelo!")
