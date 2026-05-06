# Project Architecture & Workflow: Smart Question Master

This document provides a comprehensive overview of the technical architecture, data processing workflows, model training methodologies, and user interaction design for the **Smart Question Master** project.

---

## 1. System Architecture

The system is built as a multi-stage NLP pipeline leveraging state-of-the-art Transformer models (T5). It is exposed through a modern, interactive web interface built with **Streamlit**.

### 1.1 Core Components
```mermaid
graph TD
    A[User Interface - Streamlit] --> B[Pipeline Engine]
    B --> C[PDF/Text Parser - pdfplumber]
    B --> D[Linguistic Processor - NLTK/WordNet]
    B --> E[Transformer Models - T5]
    
    subgraph "AI Models"
    E1[Fined-Tuned-T5-Small]
   
    end
    
    E --- E1
```

### 1.2 UI-Model Integration Flow
This diagram illustrates how each specific model powers the different features of the Smart Question Master interface.

```mermaid
graph TD
    User([User Input]) -- "Context" --> UI[Streamlit Frontend]
    
    subgraph "Pipeline Engine"
    UI -- "1. Identify Answers" --> M1[t5-small-qa-qg-hl]
    M1 -- "Answer Spans" --> M2[t5-small-qg-hl]
    M2 -- "2. Targeted Questions" --> Dedup[Deduplication Layer]
    
    UI -- "3. Bulk Generation" --> M3[t5-small-e2e-qg]
    M3 -- "Broad Questions" --> Dedup
    end
    
    Dedup -- "Quiz Data" --> Tab1[Tab 1: Interactive Quiz]
    Dedup -- "Study Data" --> Tab2[Tab 2: Study Guide]
    
    UI -- "Real-time Query" --> M1_QA[t5-small-qa-qg-hl]
    M1_QA -- "Answers" --> Tab3[Tab 3: Smart Assistant]
```

- **Frontend**: Streamlit-based UI for text/file input and interactive quiz management.
- **Pipeline Engine**: Orchestrates the interaction between multiple T5 models for specific tasks (Answer Extraction, QG, QA).
- **Linguistic Processor**: Uses **NLTK** for sentence tokenization and **WordNet** for semantic distractor generation.
- **Document Parser**: Uses **pdfplumber** for layout-aware text extraction from complex/double-column PDFs.

---

## 2. Technical Workflow

The application follows a structured pipeline to transform raw text into educational content:

```mermaid
flowchart LR
    Start([Input Text/PDF]) --> Parse[pdfplumber Parsing]
    Parse --> Sents[NLTK Sentence Tokenization]
    
    subgraph "Parallel Generation"
    Sents --> AE[Answer Extraction]
    AE --> QGHL[QG with Highlights]
    Sents --> E2E[End-to-End QG]
    end
    
    QGHL --> Dedup[Deduplication Layer]
    E2E --> Dedup
    
    Dedup --> Dist[Distractor Generation]
    Dist --> Final([Final MCQs & Study Guide])
```

### 2.1 Text Processing Stage
1.  **Ingestion**: Supports raw text, `.txt` files, and `.pdf` files.
2.  **Normalization**: Text is cleaned and passed to NLTK for sentence-level tokenization.
3.  **Feature Engineering**: Context is prepared with special tokens (e.g., `<hl>` for highlighting sentences/answers) as required by the T5 models.

### 2.2 Question Generation (QG) Pipeline
1.  **Answer Extraction (AE)**: A T5 model scans the context to identify "answerable" spans (entities, facts, dates).
2.  **Question Generation (HL)**: For each extracted answer, the context is modified to highlight the answer with `<hl>` tokens. The model then generates a question specifically targeting that span.
3.  **End-to-End QG**: Simultaneously, another T5 model generates a set of "free-form" questions directly from the context without predefined answers.
4.  **Deduplication**: A normalization layer compares questions from both models (AE+HL and E2E) to remove redundant or near-identical questions.

### 2.3 MCQ & Distractor Generation
For every generated question, a set of 3 distractors (wrong options) is created using a 3-tier heuristic strategy implemented in the `_get_distractors` method of the pipeline.

```mermaid
graph TD
    A[Correct Answer] --> B{Tier 1: WordNet}
    B -- Found --> C[Semantic Siblings]
    B -- Not Found --> D{Tier 2: Context}
    D -- Found --> E[Other Extracted Answers]
    D -- Not Found --> F[Tier 3: Heuristics]
    F --> G[Generic Fillers]
    
    C & E & G --> H[Shuffle & Finalize]
    H --> I[Interactive Quiz MCQ]
```

1.  **Tier 1: Semantic Search (WordNet)**: Finds coordinates (siblings in the WordNet hierarchy) of the correct answer. For example, if the answer is "Python", it finds other "programming languages".
2.  **Tier 2: Contextual Fallback**: Uses other extracted answers from the same text. If the text is about history, it might pull other dates or names found in the paragraph.
3.  **Tier 3: Heuristic Fillers**: Adds generic fillers like "None of the above" or "Information not available" if semantic or contextual options are insufficient.

The final list of options is randomized to ensure the correct answer appears in different positions.

---

## 3. Model Details & Training

The project utilizes the **T5 (Text-to-Text Transfer Transformer)** architecture, specifically fine-tuned for multi-task NLP.

### 3.1 Model Acquisition & Base
The models are derived from the **Google T5-Small** base model. This architecture treats every NLP task as a "text-to-text" problem, making it ideal for converting context into questions or answers.

### 3.2 Training Methodology & Pipeline
The models were fine-tuned using the following technical stack and process:

- **Core Libraries**:
  - `transformers`: For T5 architecture and weight management.
  - `torch`: The deep learning framework powering the tensors and gradients.
  - `nlp` (Hugging Face): Used for efficient SQuAD dataset streaming and processing.
  - `nltk`: Essential for sentence segmentation during data preparation.

- **Dataset**: Fine-tuned on the **SQuAD v1.1** (Stanford Question Answering Dataset), which contains over 100,000+ question-answer pairs on Wikipedia articles.

- **Multi-Task Training Logic**:
  Instead of separate models for every feature, we use task-specific prefixes to "prime" the T5 model:
  - **Answer Extraction**: `extract answers: <hl> {sentence} <hl> {context}`
  - **Question Generation**: `generate question: {context_with_highlighted_answer}`
  - **Question Answering**: `question: {question} context: {context}`

- **Optimization Techniques**:
  - **Label Smoothing**: Implemented in [trainer.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/trainer.py) to prevent over-fitting and improve the model's ability to handle diverse sentence structures.
  - **Data Collator**: [data_collator.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/data_collator.py) handles the preparation of training batches. It performs **Dynamic Trimming** to remove unnecessary padding and **Label Masking** so that the loss function ignores padding tokens, significantly improving training speed and performance.
  - **Freeze Embeddings**: Optional capability in [run_qg.py](file:///Users/adarshfulzele/Desktop/PDL/question_generation/run_qg.py) to freeze token embeddings, focusing training only on the higher-level logic layers.

### 3.3 Training Workflow Diagram
```mermaid
graph LR
    Data[(SQuAD v1.1)] --> Prep[prepare_data.py]
    Prep --> Formatted[Task-Formatted Data]
    
    subgraph "Training Engine"
    Formatted --> T5[T5-Small Base]
    T5 -->  FineTuned[Fine-Tuned Weights]
    end
    
    FineTuned --> Deployment[app.py / pipelines.py]
```

---

## 4. User Workflow

The end-user interacts with the system through four primary steps:

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit UI
    participant P as Pipeline Engine
    
    U->>S: Upload PDF/Text
    U->>S: Set Max Questions
    U->>S: Click Generate
    S->>P: Process Context
    P->>S: Return Questions & MCQs
    S->>U: Display Quiz Tabs
    U->>S: Submit Quiz Answer
    S->>U: Show Correct/Incorrect Feedback
    U->>S: Ask custom question in Smart Assistant
    S->>P: QA Search 
    P->>S: Return Answer
    S->>U: Display in Chat View
```

1.  **Source Upload**: User provides content via text area or file upload (PDF/TXT).
2.  **Configuration**: User sets the "Max Questions" limit to control the output volume.
3.  **Generation**: The system runs the full pipeline (AE -> QG -> Distractor Gen -> Dedup).
4.  **Interaction**:
    - **Interactive Quiz**: User answers MCQs with real-time feedback (Green for Correct, Red for Incorrect).
    - **Study Guide**: A summarized view of key facts and AI-suggested questions.
    - **Smart Assistant**: A custom QA box where users can ask specific questions. The system includes **Hallucination Detection** to reject questions that cannot be answered by the provided text.

---

## 5. Verification & Testing

- **Hallucination Prevention**: Implementation of keyword overlap checks and stop-word filtering to ensure the QA model doesn't "invent" answers outside the context.
- **Deduplication Logic**: Uses regex-based normalization to ensure a diverse set of questions.
- **Layout Testing**: Verified text extraction against complex academic papers and multi-column reports using `pdfplumber`.
