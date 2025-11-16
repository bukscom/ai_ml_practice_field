import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments


class ConversationDataset(Dataset):
    def __init__(self, conversations, tokenizer, max_length=512):
        self.conversations = conversations
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.conversations)

    def __getitem__(self, idx):
        conversation = self.conversations[idx]
        text = f"User: {conversation['input']}\nAssistant: {conversation['output']}"

        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': encoding['input_ids'].flatten()  # For causal LM, labels = input_ids
        }


class ValidatedFineTuner:
    def __init__(self, model_name="microsoft/DialoGPT-medium"):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.original_model = AutoModelForCausalLM.from_pretrained(model_name)

        # Add padding token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.fine_tuned_model = None
        self.training_history = None

    def prepare_datasets(self, conversations, test_split=0.2, val_split=0.1):
        """Split data into train/validation/test sets"""
        # First split: separate test set
        train_val, test = train_test_split(conversations, test_size=test_split, random_state=42)

        # Second split: separate validation from training
        train, val = train_test_split(train_val, test_size=val_split / (1 - test_split), random_state=42)

        print(f"Dataset splits: Train={len(train)}, Val={len(val)}, Test={len(test)}")

        # Create Dataset objects
        train_dataset = ConversationDataset(train, self.tokenizer)
        val_dataset = ConversationDataset(val, self.tokenizer)

        return train_dataset, val_dataset, test

    def evaluate_model_responses(self, test_questions, model, tokenizer, model_name=""):
        """Generate responses and evaluate"""
        responses = []

        for question in test_questions:
            prompt = f"User: {question}\nAssistant:"
            inputs = tokenizer(prompt, return_tensors="pt")

            with torch.no_grad():
                outputs = model.generate(
                    inputs['input_ids'],
                    max_length=inputs['input_ids'].shape[1] + 100,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id
                )

            # Extract only the generated part (remove input prompt)
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            response = generated_text[len(prompt):].strip()

            responses.append({
                'question': question,
                'response': response,
                'model': model_name
            })

        return responses

    def fine_tune_with_validation(self, conversations, output_dir="./fine_tuned_model"):
        """Fine-tune with proper validation"""

        # Prepare datasets
        train_dataset, val_dataset, test_data = self.prepare_datasets(conversations)

        # Training arguments with validation
        training_args = TrainingArguments(
            output_dir=output_dir,
            overwrite_output_dir=True,
            num_train_epochs=2,  # Reduced for small dataset
            per_device_train_batch_size=1,  # Smaller batch for tiny dataset
            per_device_eval_batch_size=1,
            warmup_steps=10,  # Reduced for small dataset
            weight_decay=0.01,
            logging_dir=f'{output_dir}/logs',
            logging_steps=1,  # Log every step for small dataset
            eval_strategy="steps",  # FIXED: was 'evaluation_strategy'
            eval_steps=2,  # Evaluate every 2 steps for small dataset
            save_steps=5,  # Save every 5 steps
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
        )

        # Create trainer with validation data
        trainer = Trainer(
            model=self.original_model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,  # This enables validation during training
        )

        print("Starting fine-tuning...")
        self.training_history = trainer.train()

        # Save the fine-tuned model
        trainer.save_model()
        self.tokenizer.save_pretrained(output_dir)

        # Load the fine-tuned model for evaluation
        self.fine_tuned_model = AutoModelForCausalLM.from_pretrained(output_dir)

        return test_data

    def validate_improvement(self, test_data, num_test_questions=10):
        """Compare original vs fine-tuned model performance"""

        # Extract test questions
        test_questions = [item['input'] for item in test_data[:num_test_questions]]
        expected_answers = [item['output'] for item in test_data[:num_test_questions]]

        print(f"\n{'=' * 50}")
        print("VALIDATION RESULTS")
        print(f"{'=' * 50}")

        # Test original model
        print("Testing Original Model...")
        original_responses = self.evaluate_model_responses(
            test_questions, self.original_model, self.tokenizer, "Original"
        )

        # Test fine-tuned model
        print("Testing Fine-tuned Model...")
        finetuned_responses = self.evaluate_model_responses(
            test_questions, self.fine_tuned_model, self.tokenizer, "Fine-tuned"
        )

        # Display comparison
        print(f"\n{'=' * 80}")
        print("RESPONSE COMPARISON")
        print(f"{'=' * 80}")

        for i, question in enumerate(test_questions):
            print(f"\nQuestion {i + 1}: {question}")
            print(f"Expected: {expected_answers[i][:100]}...")
            print(f"Original Model: {original_responses[i]['response'][:100]}...")
            print(f"Fine-tuned Model: {finetuned_responses[i]['response'][:100]}...")
            print("-" * 80)

        return original_responses, finetuned_responses

    def plot_training_metrics(self):
        """Plot training and validation loss"""
        if self.training_history is None:
            print("No training history available")
            return

        # Extract metrics from training history
        log_history = self.training_history.log_history

        train_loss = [log['train_loss'] for log in log_history if 'train_loss' in log]
        eval_loss = [log['eval_loss'] for log in log_history if 'eval_loss' in log]

        steps_train = [log['step'] for log in log_history if 'train_loss' in log]
        steps_eval = [log['step'] for log in log_history if 'eval_loss' in log]

        plt.figure(figsize=(12, 5))

        plt.subplot(1, 2, 1)
        plt.plot(steps_train, train_loss, label='Training Loss', color='blue')
        plt.plot(steps_eval, eval_loss, label='Validation Loss', color='red')
        plt.xlabel('Steps')
        plt.ylabel('Loss')
        plt.title('Training vs Validation Loss')
        plt.legend()
        plt.grid(True)

        plt.subplot(1, 2, 2)
        if len(eval_loss) > 1:
            plt.plot(steps_eval, eval_loss, color='red', marker='o')
            plt.xlabel('Steps')
            plt.ylabel('Validation Loss')
            plt.title('Validation Loss Over Time')
            plt.grid(True)

        plt.tight_layout()
        plt.show()


# USAGE EXAMPLE WITH VALIDATION
if __name__ == "__main__":
    # Sample legal domain data (EXPANDED for better training)
    legal_conversations = [
        {"input": "What is a contract?",
         "output": "A contract is a legally binding agreement between two or more parties that creates mutual obligations enforceable by law."},
        {"input": "How do I file a patent?",
         "output": "To file a patent, you must submit an application to the USPTO with detailed descriptions, claims, and drawings of your invention."},
        {"input": "What is copyright law?",
         "output": "Copyright law protects original works of authorship fixed in a tangible medium, giving creators exclusive rights to reproduce and distribute their work."},
        {"input": "What constitutes fair use?",
         "output": "Fair use allows limited use of copyrighted material without permission for purposes like criticism, comment, news reporting, teaching, or research."},
        {"input": "How long does a patent last?",
         "output": "Utility patents typically last 20 years from the filing date, while design patents last 15 years from the grant date."},
        {"input": "What is a trademark?",
         "output": "A trademark is a recognizable sign, design, or expression that identifies products or services of a particular source from competitors."},
        {"input": "What is intellectual property?",
         "output": "Intellectual property refers to creations of the mind, including inventions, literary works, designs, symbols, names, and images used in commerce."},
        {"input": "What is a liability?",
         "output": "A liability is a legal responsibility or obligation that arises from past transactions or events, requiring settlement through transfer of assets or services."},
        {"input": "What is breach of contract?",
         "output": "Breach of contract occurs when one party fails to perform any duty or obligation specified in the contract without legal excuse."},
        {"input": "What is due process?",
         "output": "Due process is the legal requirement that the government must respect all legal rights owed to a person according to the law."},
        {"input": "What is tort law?",
         "output": "Tort law is a body of law that addresses and provides remedies for civil wrongs not arising out of contractual obligations."},
        {"input": "What is a statute of limitations?",
         "output": "A statute of limitations is a law that sets the maximum time after an event within which legal proceedings may be initiated."},
        {"input": "What is corporate law?",
         "output": "Corporate law governs the formation, operation, and dissolution of corporations, including rights and duties of shareholders, directors, and officers."},
        {"input": "What is employment law?",
         "output": "Employment law governs the relationship between employers and employees, covering hiring, wages, working conditions, and termination."},
        {"input": "What is a legal precedent?",
         "output": "A legal precedent is a principle or rule established in a previous legal case that courts use to decide subsequent similar cases."},
        {"input": "What is jurisdiction?",
         "output": "Jurisdiction is the official power to make legal decisions and judgments, typically limited by geographic area or type of case."},
        {"input": "What is civil law?",
         "output": "Civil law is a legal system where laws are written into a collection of codes and statutes, with judicial decisions playing a limited role."},
        {"input": "What is criminal law?",
         "output": "Criminal law is the body of law that relates to crime and punishment, defining conduct that threatens public safety and welfare."},
        {"input": "What is constitutional law?",
         "output": "Constitutional law is the body of law derived from a constitution that establishes the framework for government and fundamental rights."},
        {"input": "What is administrative law?",
         "output": "Administrative law governs the activities of government agencies, including rulemaking, adjudication, and enforcement of regulatory agenda."}
    ]

    print(f"Total conversations: {len(legal_conversations)}")

    # Check if we have enough data for meaningful splits
    if len(legal_conversations) < 10:
        print("WARNING: Dataset is very small. Consider adding more examples for better fine-tuning results.")
        print("For demonstration purposes, we'll proceed with reduced validation requirements.")

    # Initialize fine-tuner
    fine_tuner = ValidatedFineTuner()

    try:
        # Fine-tune with validation
        test_data = fine_tuner.fine_tune_with_validation(legal_conversations)

        # Validate the improvement
        fine_tuner.validate_improvement(test_data)

        # Plot training metrics
        fine_tuner.plot_training_metrics()

        print("\nFine-tuning validation complete!")

    except Exception as e:
        print(f"Error during fine-tuning: {e}")
        print("This might be due to:")
        print("1. Small dataset size")
        print("2. Hardware limitations")
        print("3. Version compatibility issues")

        # Fallback: Simple comparison without training
        print("\nFalling back to simple model comparison...")
        test_questions = [conv['input'] for conv in legal_conversations[:3]]

        original_responses = fine_tuner.evaluate_model_responses(
            test_questions, fine_tuner.original_model, fine_tuner.tokenizer, "Original"
        )

        for resp in original_responses:
            print(f"Q: {resp['question']}")
            print(f"A: {resp['response']}")
            print("-" * 50)
