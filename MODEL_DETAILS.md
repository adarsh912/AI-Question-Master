# T5 Model Architecture & Training Deep-Dive

This document focuses exclusively on the technical details of the **T5 (Text-to-Text Transfer Transformer)** model used in this project, its pre-training objectives, and the fine-tuning process for question generation.

---

## 1. T5 Architecture Overview

T5, introduced by Google Research, is a unified framework that treats every NLP task as a text-to-text problem.

### 1.1 Encoder-Decoder Structure
Unlike BERT (Encoder-only) or GPT (Decoder-only), T5 uses a standard **Encoder-Decoder Transformer** architecture.

```mermaid
graph LR
    Input[Input Text] --> Encoder[Transformer Encoder]
    Encoder --> Latent[Shared Hidden States]
    Latent --> Decoder[Transformer Decoder]
    Decoder --> Output[Target Text]
    
    subgraph "Encoder Block"
    E1[Self-Attention] --> E2[Feed Forward]
    end
    
    subgraph "Decoder Block"
    D1[Self-Attention] --> D2[Encoder-Decoder Attention] --> D3[Feed Forward]
    end
```

- **Encoder**: Processes the input sequence and creates a high-dimensional representation.
- **Decoder**: Generates the output sequence one token at a time, attending to the encoder's output.

---

## 2. Pre-training: Span Corruption

T5 is pre-trained on the **C4 (Colossal Clean Crawled Corpus)** dataset using a "denoising" objective called **Span Corruption**.

### 2.1 Pre-training Objective
Instead of predicting single masked tokens (like BERT), T5 masks entire spans of text with unique "sentinel" tokens (`<extra_id_0>`, `<extra_id_1>`, etc.).

```mermaid
graph TD
    Raw["Original: 'The quick brown fox jumps over the lazy dog'"]
    Corrupt["Input: 'The quick <extra_id_0> jumps over <extra_id_1> dog'"]
    Target["Target: '<extra_id_0> brown fox <extra_id_1> the lazy <extra_id_2>'"]
    
    Raw --> Corrupt
    Raw --> Target
```

---

## 3. Fine-Tuning for Question Generation

In this project, the pre-trained T5-Small model is fine-tuned to transform specific context into questions and answers.

### 3.1 Multi-Task Learning
We leverage the "Text-to-Text" nature of T5 by using task-specific prefixes during fine-tuning on the **SQuAD v1.1** dataset.

| Task | Input Prefix | Example Input | Example Output |
| :--- | :--- | :--- | :--- |
| **Answer Extraction** | `extract answers:` | `extract answers: <hl> Python was released in 1991. <hl> ...` | `1991 <sep>` |
| **QG (Highlighted)** | `generate question:` | `generate question: Python was released in <hl> 1991 <hl>.` | `When was Python released?` |
| **End-to-End QG** | `generate questions:` | `generate questions: Python is a high-level language...` | `What is Python? <sep> ...` |

### 3.2 Fine-Tuning Pipeline
The fine-tuning is handled by the scripts in this repository:

1.  **Data Preparation**: [prepare_data.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/prepare_data.py) converts SQuAD JSON into the text-to-text format.
2.  **Collator**: [data_collator.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/data_collator.py) handles dynamic padding and tensor preparation.
3.  **Training**: [run_qg.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/run_qg.py) executes the training loop using the [Trainer](file:///Users/adarshfulzele/Desktop/PDL/question_generation/trainer.py) class.

- **Optimization Techniques**:
  - **Label Smoothing**: Implemented in [trainer.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/trainer.py) to prevent over-fitting and improve the model's ability to handle diverse sentence structures.
  - **Data Collator (T2TDataCollator)**: Found in [data_collator.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/data_collator.py), this component is vital for training efficiency:
    - **Dynamic Trimming**: Removes redundant padding from batches to save GPU memory and speed up processing.
    - **Label Masking**: Replaces padding tokens with `-100` in the target labels, ensuring the model's loss calculation ignores "padding" and only focuses on real text.
    - **Teacher Forcing (Shift-Right)**: Prepares the `decoder_input_ids` by shifting the target sequence to the right, a requirement for the T5 architecture during training.
  - **Freeze Embeddings**: Optional capability in [run_qg.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/run_qg.py) to freeze token embeddings, focusing training only on the higher-level logic layers.

### 3.3 Training Workflow Diagram
```mermaid
sequenceDiagram
    participant D as SQuAD Dataset
    participant P as Data Processor
    participant M as T5-Small Base
    participant T as Trainer
    
    D->>P: Load JSON
    P->>P: Format with Task Prefixes
    P->>T: Tokenized Tensors
    M->>T: Initial Weights
    T->>T: Backpropagation (AdamW)
    T->>T: Label Smoothing
    T->>M: Optimized Weights
```

---

## 4. Post-Generation: MCQ Logic

While T5 handles the generation of the question and the correct answer, a separate heuristic layer is responsible for creating the Multiple Choice options.

### 4.1 Distractor Generation Strategy
The system uses a fallback-based approach to ensure three plausible distractors are always available:

1.  **WordNet Semantic Siblings**: 
    - Uses the `nltk.corpus.wordnet` library.
    - Identifies the hypernym (parent category) of the answer and retrieves other hyponyms (siblings).
    - *Example*: Answer "Apple" -> Parent "Fruit" -> Siblings "Banana", "Orange", "Grape".

2.  **Contextual Answer Sampling**:
    - If WordNet returns insufficient results, the system samples other answers extracted from the same context by the `t5-small-qa-qg-hl` model.
    - This ensures distractors are relevant to the topic of the text.

3.  **Static Fillers**:
    - Final fallback to ensure a complete set of 4 options (1 correct + 3 distractors).
    - Includes phrases like "None of the above" or "Not mentioned in text".

---

## 6. Technical Glossary & Component Breakdown

To ensure a complete understanding of the project, here is a detailed breakdown of every key term and component used in the architecture and training workflow.

### 6.1 Architecture Terms
- **Transformer**: The underlying neural network architecture that uses "Self-Attention" to weigh the importance of different words in a sentence, regardless of their distance from each other.
- **Encoder**: The half of the Transformer that "reads" and understands the input text, converting it into a complex numerical representation (hidden states).
- **Decoder**: The half of the Transformer that "writes" the output text, using the encoder's representations to generate words one by one.
- **T5 (Text-to-Text Transfer Transformer)**: A specific Transformer model by Google that treats every task (translation, Q&A, summarization) as converting one string of text into another string of text.

### 6.2 Pre-training & Training Terms
- **Pre-training**: The initial phase where a model learns general language rules by reading massive datasets (like the C4 corpus) before it is taught specific tasks.
- **Span Corruption (Denoising)**: T5's specific pre-training method where it learns to fill in missing chunks of text (spans) marked by sentinel tokens like `<extra_id_0>`.
- **Fine-Tuning**: The process of taking a pre-trained model and training it further on a smaller, specific dataset (like SQuAD) to perform a particular task (like Question Generation).
- **SQuAD (Stanford Question Answering Dataset)**: A benchmark dataset of 100,000+ pairs of Wikipedia paragraphs and human-written questions/answers used to teach models how to perform Q&A.
- **Backpropagation**: The mathematical process used during training to calculate how much each "weight" in the model contributed to an error, allowing the model to correct itself.
- **AdamW Optimizer**: The algorithm that actually updates the model's weights during training. The "W" stands for Weight Decay, which helps prevent the model from becoming too complex (overfitting).

### 6.3 Optimization & Logic Terms
- **Label Smoothing**: A technique that prevents the model from becoming "too sure" of itself. By slightly softening the target labels, it forces the model to learn broader patterns rather than just memorizing the training data.
- **Dynamic Trimming**: A process in the [Data Collator](file:///Users/adarshfulzele/Desktop/PDL/question_generation/data_collator.py) that cuts off extra padding in a batch, ensuring the GPU doesn't waste time processing empty space.
- **Teacher Forcing**: A training strategy where the model is given the "ground truth" previous word while trying to predict the next word, helping it stay on track during the early stages of learning.
- **Deduplication**: A custom logic layer in the UI that uses regex-based normalization to ensure the same question isn't shown twice if generated by different models.
- **Hallucination Detection**: A security check in the QA pipeline that compares the keywords in a user's question with the context text. If there is no overlap, the system refuses to answer to avoid "making things up."
- **Hypernyms & Hyponyms (WordNet)**: Linguistic terms for "Parent" (Hypernym) and "Child" (Hyponym) categories. Used in MCQ generation to find plausible wrong options (e.g., "Fruit" is the hypernym of "Apple").

---

## 7. Technical Specifications

- **Model Size**: T5-Small (~60 million parameters).
- **Optimizer**: AdamW with linear learning rate decay.
- **Special Tokens Added**:
    - `<hl>`: Used to highlight specific sentences or answer spans in the context.
    - `<sep>`: Used to separate multiple answers or questions in a single output string.
- **Label Smoothing**: A value (typically 0.1) is used during training to prevent the model from becoming overconfident, leading to better generation quality and less repetition.


