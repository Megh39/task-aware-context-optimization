
# Task-Aware Context Compression and Response Token Allocation for Large Language Models

An experimental framework for reducing LLM input and output token consumption through task-intent classification, task-aware context compression, and adaptive response-token allocation.

---

## Overview

Large Language Models (LLMs) process information using tokens. Long input contexts increase processing requirements, while unnecessarily large output-token limits can result in wasted generation capacity.

However, simply reducing token consumption is not sufficient. Removing important context can reduce answer accuracy, while restricting output tokens too aggressively can produce incomplete responses.

This project investigates whether adapting both input-context compression and output-token allocation according to the requested task can improve token efficiency while preserving response quality.

The proposed system combines four components:

1. **Task-intent classification:** Identifies the category of the requested task.
2. **Task-aware context compression:** Selects context relevant to the identified task.
3. **Adaptive response-token allocation:** Estimates an appropriate output-token budget.
4. **LLM response generation:** Generates the final response using the compressed context and allocated output budget.

The project evaluates these components individually and as an integrated system using Super-NaturalInstructions and LongBench.

## Research Question

**Can task-aware context compression and intent-aware response-token allocation improve LLM task performance per token compared with generic compression and fixed output-token budgets?**

### Objectives

- Develop a lightweight task-intent classifier.
- Reduce input-token consumption through context compression.
- Preserve task-relevant information during compression.
- Allocate output-token budgets according to task characteristics.
- Compare task-aware methods against generic and fixed-budget baselines.
- Evaluate the combined system using task-specific quality and efficiency metrics.
- Analyze the trade-offs between response quality, token consumption, and processing latency.

---

## System Architecture

The proposed pipeline consists of four interconnected components.

```mermaid
flowchart TD
    A["Task Instruction + Input Context"] --> B["Task-Intent Classifier"]
    B --> C["Predicted Task Category"]
    C --> D["Task-Aware Context Compressor"]
    C --> E["Adaptive Output-Token Allocator"]
    A --> D
    D --> F["Compressed Context"]
    E --> G["Output Token Budget"]
    F --> H["LLM Generator"]
    G --> H
    A --> H
    H --> I["Generated Response"]
    I --> J["Quality and Efficiency Evaluation"]
```

### Component Description

| Component              | Responsibility                                               | Output                  |
| ---------------------- | ------------------------------------------------------------ | ----------------------- |
| Task-intent classifier | Identifies the requested operation                           | Predicted task category |
| Context compressor     | Selects relevant information from the input context          | Compressed context      |
| Output-token allocator | Estimates the required response-token limit                  | Output-token budget     |
| LLM generator          | Generates the response using the supplied context and budget | Final response          |

### Task-Intent Taxonomy

The classifier uses eight project-defined task categories.

| Category                   | Description                                    | Example                                |
| -------------------------- | ---------------------------------------------- | -------------------------------------- |
| `question_answering`     | Answering questions using supplied information | What year was the company founded?     |
| `summarization`          | Condensing longer content                      | Summarize this research paper.         |
| `classification`         | Assigning an input to a category               | Is this email spam?                    |
| `information_extraction` | Extracting specified information               | Extract all dates from this document.  |
| `rewriting`              | Transforming existing text                     | Rewrite this paragraph professionally. |
| `reasoning`              | Performing logical or multi-step analysis      | Determine why this algorithm fails.    |
| `explanation`            | Explaining concepts or processes               | Explain how this algorithm works.      |
| `other_unknown`          | Tasks that do not fit the other categories     | Unclassified instructions              |

These are project-defined groupings of Super-NaturalInstructions task types, not the dataset's original canonical labels.

---

## Datasets

Two primary datasets are used for different experimental purposes.

### 1. Super-NaturalInstructions

Used for task-intent classifier preparation, training, and evaluation.

| Property                  |            Value |
| ------------------------- | ---------------: |
| Prepared task definitions |            1,613 |
| Prepared examples         |           80,594 |
| Training examples         |            1,287 |
| Validation examples       |              163 |
| Test examples             |              163 |
| Split strategy            | Task-level split |

The task-level split prevents examples from the same task definition from appearing across different partitions.

### 2. LongBench

Used to evaluate long-context understanding, context compression, and response-token allocation.

| Dataset         | Task family        | Evaluation focus                  |
| --------------- | ------------------ | --------------------------------- |
| HotpotQA        | Question answering | Multi-document and multi-hop QA   |
| QASPER          | Question answering | Scientific-paper QA               |
| MultiFieldQA-en | Question answering | Long-document QA                  |
| NarrativeQA     | Question answering | Narrative comprehension           |
| GovReport       | Summarization      | Government-report summarization   |
| MultiNews       | Summarization      | Multi-document news summarization |
| TREC            | Classification     | Question-type classification      |

Not every dataset was included in every completed generation experiment. Dataset eligibility and context-window constraints affected the final pilot sample selection.

---

## Experimental Setup

| Parameter               | Configuration   |
| ----------------------- | --------------- |
| Base LLM                | Qwen3 1.7B      |
| Model quantization      | Q4_K_M          |
| Inference framework     | Ollama          |
| Context window          | 4,096 tokens    |
| Temperature             | 0               |
| Thinking mode           | Disabled        |
| Classification features | TF-IDF          |
| Selected classifier     | Linear SVM      |
| Generation environment  | Local inference |

All generation comparisons use the same base model and controlled decoding settings within each experiment.

Reference answers are used for evaluation and appropriate calibration, but are not supplied to the generator during inference.

---

# Experiments and Results

## Experiment 1: Task-Intent Classification

### Objective

Evaluate whether a lightweight machine-learning classifier can identify the category of a task instruction.

### Models Compared

Three approaches were evaluated:

1. TF-IDF + Logistic Regression
2. TF-IDF + Linear SVM
3. Sentence Transformer embeddings + Logistic Regression

The Linear SVM was selected using validation Macro-F1.

### Validation Results

| Model                        | Accuracy | Macro-F1 | Weighted-F1 |
| ---------------------------- | -------: | -------: | ----------: |
| TF-IDF + Linear SVM          |   95.09% |   0.7805 |      0.9480 |
| TF-IDF + Logistic Regression |   93.25% |   0.7455 |      0.9303 |
| MiniLM + Logistic Regression |   87.12% |   0.6901 |      0.8784 |

### Final Test Results

| Metric      |  Score |
| ----------- | -----: |
| Accuracy    | 92.02% |
| Macro-F1    | 0.6813 |
| Weighted-F1 | 0.9162 |

### Analysis

The Linear SVM achieved the highest validation performance and was selected for the final test evaluation.

The test accuracy of 92.02% indicates that most examples were classified correctly. However, the Macro-F1 score of 0.6813 reveals uneven performance across task categories.

The dataset contains significant class imbalance, particularly for explanation and summarization.

This limitation is important because classification errors can propagate into the downstream compression and output-allocation components.

**Key finding:** A lightweight TF-IDF-based classifier performed effectively on the overall test distribution, but minority task categories remain a weakness.

---

## Experiment 2: Task-Aware Context Compression

### Objective

Determine whether task-aware context compression can reduce input-token consumption while preserving task performance.

### Methods Compared

| Method               | Description                                              |
| -------------------- | -------------------------------------------------------- |
| Full context         | Original context supplied without compression            |
| Generic compression  | General-purpose TF-IDF compression                       |
| Task-aware oracle    | Task-aware compression using the known task category     |
| Task-aware predicted | Task-aware compression using the classifier's prediction |
| Truncation           | Simple context truncation                                |

### Experimental Scope

| Property               | Value |
| ---------------------- | ----: |
| Selected examples      |    50 |
| Datasets               |     5 |
| Compression methods    |     5 |
| Successful generations |   250 |
| Examples per dataset   |    10 |

### Token-Efficiency Results

| Method               | Mean input tokens | Mean output tokens | Mean total tokens |
| -------------------- | ----------------: | -----------------: | ----------------: |
| Full context         |          2,847.90 |              59.34 |          2,907.24 |
| Generic compression  |          2,688.30 |              55.88 |          2,744.18 |
| Task-aware oracle    |          2,668.08 |              53.54 |          2,721.62 |
| Task-aware predicted |          2,679.26 |              51.86 |          2,731.12 |
| Truncation           |          2,662.68 |              54.76 |          2,717.44 |

### Total-Token Reduction

| Method               | Reduction compared with full context |
| -------------------- | -----------------------------------: |
| Generic compression  |                                5.61% |
| Task-aware oracle    |                                6.38% |
| Task-aware predicted |                                6.06% |
| Truncation           |                                6.53% |

### Task-Specific Quality Results

**Question Answering**

| Method               | Mean quality |
| -------------------- | -----------: |
| Full context         |       0.1548 |
| Generic compression  |       0.1764 |
| Task-aware oracle    |       0.2057 |
| Task-aware predicted |       0.2196 |
| Truncation           |       0.1547 |

**Summarization**

| Method               | Mean quality |
| -------------------- | -----------: |
| Full context         |       0.1340 |
| Generic compression  |       0.1556 |
| Task-aware oracle    |       0.1404 |
| Task-aware predicted |       0.1497 |
| Truncation           |       0.1324 |

### Pipeline Latency

| Method               | Mean pipeline time |
| -------------------- | -----------------: |
| Full context         |            13.33 s |
| Generic compression  |            12.55 s |
| Task-aware oracle    |            12.39 s |
| Task-aware predicted |            12.00 s |
| Truncation           |             4.71 s |

### Analysis

The compression experiment demonstrated that input-token consumption could be reduced without consistently reducing measured task quality.

Task-aware predicted compression achieved the highest recorded mean quality in the question-answering subset. However, generic compression performed best in the summarization subset.

This indicates that the effectiveness of context compression depends on the task family.

Truncation achieved the lowest token consumption and processing time, but its quality results were not consistently competitive.

**Key finding:** Task-aware compression showed promising results for question answering, while generic compression remained competitive for summarization. No single compression strategy consistently outperformed all alternatives.

---

## Experiment 3: Adaptive Response-Token Allocation

### Objective

Investigate whether output-token budgets can be adapted to task characteristics instead of using a fixed maximum output length.

### Strategies Compared

| Strategy | Description         |                                    Budget |
| -------- | ------------------- | ----------------------------------------: |
| O1       | Fixed small         |                                        32 |
| O2       | Fixed medium        |                                       128 |
| O3       | Fixed large         |                                       512 |
| O4       | Task-category-based |                           Depends on task |
| O5       | Rule-based adaptive | Depends on task and input characteristics |

### Task-Category-Based Budgets

| Task category          | Output budget |
| ---------------------- | ------------: |
| Classification         |            16 |
| Information extraction |            32 |
| Other/unknown          |            48 |
| Explanation            |            48 |
| Question answering     |            64 |
| Reasoning              |            64 |
| Rewriting              |           144 |
| Summarization          |           304 |

### Experimental Scope

| Property              | Value |
| --------------------- | ----: |
| Datasets              |     5 |
| Examples              |     5 |
| Allocation strategies |     5 |
| Total generations     |    25 |
| Natural stops         |    15 |
| Length stops          |    10 |

### Dataset-Specific Results

| Dataset                  |     O1 |     O2 |     O3 |     O4 |     O5 |
| ------------------------ | -----: | -----: | -----: | -----: | -----: |
| GovReport ROUGE-L        | 0.1687 | 0.3402 | 0.2250 | 0.2391 | 0.2273 |
| MultiNews ROUGE-L        | 0.0566 | 0.1905 | 0.1742 | 0.1742 | 0.1742 |
| MultiFieldQA-en Token F1 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| QASPER Token F1          | 0.2000 | 0.5694 | 0.3197 | 0.2857 | 0.2857 |
| TREC Exact Match         | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

*Each dataset contributes only one example. These values are pilot observations, not general performance estimates.*

### Analysis

The experiment demonstrated that different tasks have different output-length requirements.

Short classification and question-answering responses often required fewer tokens, while summarization and scientific question answering could require larger output budgets.

The fixed medium strategy achieved the highest measured quality on both summarization examples and the QASPER example.

The adaptive strategies did not consistently outperform fixed budgets.

Length stops also indicate that some output budgets may have been too restrictive. However, reaching the configured limit does not automatically establish that a response was incomplete.

**Key finding:** Adaptive output allocation is feasible, but the current policy requires better response-length estimation and safeguards against restrictive budgets.

---

## Experiment 4: Combined-System Evaluation

### Objective

Evaluate the combined behaviour of context compression and adaptive response-token allocation.

Unlike the previous experiments, this experiment directly evaluates the integrated configurations.

### Configurations

| ID | Context strategy                | Output strategy |
| -- | ------------------------------- | --------------- |
| S1 | Full context                    | Fixed large     |
| S2 | Generic TF-IDF compression      | Fixed large     |
| S3 | Improved task-aware compression | Fixed large     |
| S4 | Full context                    | Adaptive        |
| S5 | Generic TF-IDF compression      | Adaptive        |
| S6 | Improved task-aware compression | Adaptive        |

### Experimental Scope

| Property          | Value |
| ----------------- | ----: |
| Selected examples |     9 |
| Datasets          |     5 |
| Configurations    |     6 |
| Total generations |    54 |
| Natural stops     |    45 |
| Length stops      |     9 |

### Dataset Coverage

| Dataset         | Examples |
| --------------- | -------: |
| GovReport       |        1 |
| MultiNews       |        2 |
| MultiFieldQA-en |        2 |
| QASPER          |        2 |
| TREC            |        2 |
| HotpotQA        |        0 |
| NarrativeQA     |        0 |

HotpotQA and NarrativeQA were not included because no eligible examples were available under the applied selection constraints.

### Input-Token Reduction

| Dataset         | Full context | Generic compression | Task-aware compression |
| --------------- | -----------: | ------------------: | ---------------------: |
| GovReport       |        2,761 |               1,454 |                  1,453 |
| MultiNews       |      1,135.5 |                 597 |                  611.5 |
| MultiFieldQA-en |      2,500.5 |             1,299.5 |                  1,239 |
| QASPER          |        2,997 |             1,520.5 |                  1,527 |
| TREC            |      2,685.5 |             1,392.5 |                  1,381 |

Compression reduced input-token consumption by approximately 46% to 50% across the evaluated datasets.

### Dataset-Specific Quality

**GovReport: ROUGE-L**

| Configuration |  Score |
| ------------- | -----: |
| S1            | 0.2228 |
| S2            | 0.2321 |
| S3            | 0.1212 |
| S4            | 0.2537 |
| S5            | 0.2321 |
| S6            | 0.1298 |

**MultiNews: ROUGE-L**

| Configuration |  Score |
| ------------- | -----: |
| S1            | 0.1635 |
| S2            | 0.1491 |
| S3            | 0.1489 |
| S4            | 0.1618 |
| S5            | 0.1530 |
| S6            | 0.1538 |

**MultiFieldQA-en**

All six configurations achieved the same measured results:

| Metric      | Score |
| ----------- | ----: |
| Token F1    |  0.75 |
| Exact Match |  0.50 |

**QASPER: Token F1**

| Configuration |  Score |
| ------------- | -----: |
| S1            | 0.3963 |
| S2            | 0.2971 |
| S3            | 0.2699 |
| S4            | 0.2955 |
| S5            | 0.2955 |
| S6            | 0.2836 |

**TREC**

| Configuration | Accuracy | Macro-F1 |
| ------------- | -------: | -------: |
| S1            |     1.00 |     1.00 |
| S2            |     0.50 |   0.3333 |
| S3            |     0.50 |   0.3333 |
| S4            |     1.00 |     1.00 |
| S5            |     0.50 |   0.3333 |
| S6            |     0.50 |   0.3333 |

### Generation Termination

| Configuration | Natural stops | Length stops |
| ------------- | ------------: | -----------: |
| S1            |             9 |            0 |
| S2            |             9 |            0 |
| S3            |             9 |            0 |
| S4            |             6 |            3 |
| S5            |             7 |            2 |
| S6            |             5 |            4 |

### Analysis

The combined-system experiment demonstrated substantial input-token reductions, but the effect on response quality varied by dataset.

MultiFieldQA-en showed the most favourable result: approximately half the input tokens were retained while all configurations achieved identical measured quality.

However, improved task-aware compression performed poorly on the GovReport and QASPER examples compared with some baselines. On TREC, full-context configurations outperformed compressed configurations.

An important issue was also identified in task-intent prediction. The predicted intents did not match the expected task families for the selected E4 dataset groups.

For QASPER, the classifier predicted `classification` instead of `question_answering`. This resulted in an adaptive output budget of only 16 tokens, and all six adaptive generations reached their output limits.

This demonstrates an error-propagation problem: incorrect task classification can affect both context compression and output-token allocation.

**Key finding:** The combined system demonstrated substantial input-token reduction and successful integration of its components, but consistent improvements in task quality and overall performance per token were not established.

---

# Overall Findings

| Experiment          | Main achievement                                | Main limitation                                               |
| ------------------- | ----------------------------------------------- | ------------------------------------------------------------- |
| E1: Classification  | 92.02% test accuracy                            | Lower Macro-F1 and minority-class weaknesses                  |
| E2: Compression     | Reduced token consumption                       | Quality varied by task family                                 |
| E3: Allocation      | Demonstrated task-dependent output requirements | Adaptive policy did not consistently outperform fixed budgets |
| E4: Combined system | Approximately 46–50% input-token reduction     | Inconsistent quality and classifier error propagation         |

## Conclusion

The project demonstrates the feasibility of integrating task-intent classification, context compression, and adaptive response-token allocation into a single LLM processing pipeline.

The experiments show that context compression can substantially reduce input-token consumption. However, reduced token consumption does not guarantee preserved task quality.

Task-aware compression performed competitively on some question-answering examples, while generic compression performed well on summarization. Adaptive output allocation also demonstrated potential, but its effectiveness depended on task complexity and the reliability of the predicted task category.

The combined-system evaluation exposed an important architectural limitation: upstream classification errors can propagate into downstream processing decisions.

Consequently, the current experimental results demonstrate promising token-efficiency improvements in selected cases, but do not establish a consistent or statistically significant improvement in task performance per token.

The results should be interpreted as pilot findings rather than a conclusive benchmark evaluation.

---

## Limitations

- The E2 experiment is a 50-example development pilot, not an untouched final evaluation.
- E3 contains only five examples across five datasets.
- E4 contains only nine examples across five datasets.
- HotpotQA and NarrativeQA were not represented in the completed E4 expansion.
- Class imbalance affected task-intent classification performance.
- Incorrect task predictions affected downstream compression and output allocation.
- Some generations reached their configured output-token limits.
- Automated evaluation metrics do not fully measure correctness, completeness, or instruction adherence.
- The experiments do not support broad statistical-significance claims.

## Future Work

1. Improve classification performance on underrepresented task categories.
2. Introduce confidence-aware intent prediction and fallback policies.
3. Improve task-conditioned compression and document coverage.
4. Add minimum output-budget safeguards.
5. Evaluate larger and more representative samples from all seven LongBench datasets.
6. Conduct paired statistical analysis where sample sizes support it.
7. Perform manual evaluation of response correctness and completeness.
8. Investigate the trade-off between token consumption, quality, compression overhead, and end-to-end latency.

---

## Technology Stack

| Category               | Technology                         |
| ---------------------- | ---------------------------------- |
| Programming language   | Python                             |
| Data processing        | Pandas, NumPy                      |
| Machine learning       | Scikit-learn                       |
| Text embeddings        | Sentence Transformers              |
| Text ranking           | TF-IDF, BM25                       |
| LLM inference          | Ollama                             |
| Language model         | Qwen3 1.7B Q4_K_M                  |
| Evaluation             | Dataset-specific automated metrics |
| Visualization          | Matplotlib                         |
| Experiment environment | Jupyter Notebook                   |

---

## Repository Structure

The repository is organized into dataset preparation, experiment notebooks, reusable components, and saved experimental results.

```text
task-aware-context-optimization/
│
├── notebooks/
│   ├── 001_dataset_exploration_and_preparation.ipynb
│   ├── 002_task_intent_classification.ipynb
│   ├── 003_context_compression_experiments.ipynb
│   ├── 004_adaptive_output_allocation.ipynb
│   ├── 005_combined_system_evaluation.ipynb
│   └── 006_final_analysis_and_visualization.ipynb
│
├── results/
│   ├── E1_task_intent_classification/
│   ├── E2_context_compression/
│   ├── E3_output_allocation/
│   ├── E4_combined_system/
│   └── archive/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── figures/
│
├── doc.md
├── README.md
└── requirements.txt
```

The directory structure describes the intended organization. Actual file and module availability should be checked against the repository before treating every listed path as implemented.

---

## Running the Project

### Prerequisites

- Python 3.11
- Jupyter Notebook or VS Code
- Ollama
- Qwen3 1.7B model
- Required Python dependencies

### 1. Clone the repository

```bash
git clone <repository-url>
cd task-aware-context-optimization
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows**

```bash
.venv\Scripts\activate
```

**Linux/macOS**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the LLM

Install Ollama and pull the model:

```bash
ollama pull qwen3:1.7b
```

Ensure the Ollama service is running before executing the generation experiments.

### 5. Execute the notebooks

Run the notebooks in experimental order:

1. Dataset preparation.
2. Task-intent classification.
3. Context compression.
4. Adaptive output allocation.
5. Combined-system evaluation.
6. Final analysis and visualization.

The final analysis notebook reads the saved experiment results and generates tables and visualizations without rerunning model inference.

---

## Reproducibility

The experiments store structured outputs to support analysis without repeating expensive local inference.

Depending on the experiment, saved artifacts include:

- Run configurations.
- Selected example identifiers.
- Prepared prompts.
- Classifier predictions.
- Compression selections and diagnostics.
- Per-example generation records.
- Evaluation results.
- Quality and efficiency summaries.
- Failure and exclusion records.

JSONL files store per-example records, while CSV files store tabular summaries.

The canonical experiment result folders should be used for reporting. Older and intermediate runs are retained separately in the archive.

## References

1. LongBench: A Benchmark for Long-Context Understanding. https://arxiv.org/abs/2308.14508
2. Super-NaturalInstructions: Generalization via Declarative Instructions on 1600+ NLP Tasks. https://arxiv.org/abs/2204.07705
3. LLMLingua: Compressing Prompts for Accelerated Inference of Large Language Models. https://arxiv.org/abs/2310.05736

---

## Project Status

**Status:** Experimental implementation and pilot evaluation completed.

The project demonstrates an integrated approach to task-aware context compression and response-token allocation. The completed experiments identify promising token-efficiency improvements, task-dependent quality trade-offs, and limitations in classifier reliability and adaptive budget selection.

The results provide a foundation for further evaluation and improvement rather than a claim of universal performance gains.
