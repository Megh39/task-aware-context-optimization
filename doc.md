
# Final Experimental Analysis and Discussion

## Project Title

**Task-Aware Context Compression and Response Token Allocation for Large Language Models**

## 1. Introduction

Large Language Models (LLMs) process information through input and output tokens. Long input contexts increase processing requirements, while excessively large output-token limits can result in unnecessary generation. However, reducing token consumption without considering the task can remove important information or restrict responses before the requested task is complete.

This project investigated whether task-aware context compression and intent-aware response-token allocation could improve LLM token efficiency while preserving task performance.

The proposed system consists of four components:

1. A task-intent classifier that identifies the type of task.
2. A context compressor that retains information relevant to the identified task.
3. An adaptive response-token allocator that estimates an appropriate output budget.
4. An LLM generator that produces the response using the compressed context and allocated output budget.

Four experiments were conducted to investigate the individual components and their combined behaviour.

## 2. Experimental Setup

The experiments used the Qwen3 1.7B model through Ollama, with temperature set to 0, thinking disabled, and a configured context window of 4,096 tokens.

Two datasets were used for different purposes:

- **Super-NaturalInstructions:** Used to prepare task-intent classification data and support allocator calibration.
- **LongBench:** Used to evaluate context compression, output allocation, and the combined system.

The selected LongBench datasets included HotpotQA, QASPER, MultiFieldQA-en, NarrativeQA, GovReport, MultiNews, and TREC. However, not every dataset was included in every completed generation experiment.

Task-specific metrics were used:

- Question answering: token-level F1 and, where available, Exact Match.
- Summarization: ROUGE-L F1.
- Classification: accuracy and Macro-F1.
- Efficiency: input tokens, output tokens, total tokens, processing time, and generation latency.

The same examples were used across methods within each experiment's comparisons. Reference answers were excluded from generation prompts.

## 3. Experiment 1: Task-Intent Classification

### 3.1 Objective

The first experiment developed a classifier capable of identifying the requested task category. The classifier is important because its predictions are subsequently used by the task-aware compressor and adaptive output allocator.

Eight project-defined task categories were used:

- Question answering
- Summarization
- Classification
- Information extraction
- Rewriting
- Reasoning
- Explanation
- Other or unknown

The classification dataset was split at the task level into training, validation, and test partitions. This was intended to prevent examples belonging to the same task from appearing across different partitions.

### 3.2 Models evaluated

Three approaches were compared:

1. TF-IDF with Logistic Regression.
2. TF-IDF with Linear Support Vector Machine (Linear SVM).
3. Sentence Transformer embeddings with Logistic Regression.

The Linear SVM model was selected using validation Macro-F1.

### 3.3 Results

| Metric        | Result |
| ------------- | -----: |
| Test accuracy | 92.02% |
| Macro-F1      | 0.6813 |
| Weighted-F1   | 0.9162 |

The classifier achieved an accuracy of 92.02%, indicating that most test examples were assigned the correct task category.

However, the Macro-F1 score of 0.6813 was considerably lower than the weighted-F1 score of 0.9162. This difference indicates that performance was uneven across task categories.

The dataset contained substantial class imbalance. In particular, explanation and summarization had relatively few examples. The classifier performed poorly on these underrepresented categories, with explanation receiving an F1 score of 0 in the test evaluation.

### 3.4 Discussion

The results indicate that a lightweight TF-IDF and Linear SVM classifier can identify many task types effectively. Its high accuracy and weighted-F1 demonstrate strong performance on the more frequently represented classes.

However, the lower Macro-F1 reveals a weakness in handling less frequent categories. This is important because downstream components depend on the predicted task category. A classification error can therefore affect both context selection and output-token allocation.

**Finding:** The classifier provides a functional task-intent prediction component, but its performance across minority classes requires improvement before it can be considered reliable for general deployment.

## 4. Experiment 2: Task-Aware Context Compression

### 4.1 Objective

The second experiment investigated whether context compression could reduce input-token consumption while preserving task performance.

Five methods were compared:

1. Full context: the original context was supplied to the LLM.
2. Generic compression: a general-purpose TF-IDF-based compression method.
3. Task-aware oracle compression: compression using the known task category.
4. Task-aware predicted compression: compression using the classifier's predicted category.
5. Truncation: a baseline that retained the context according to a simple truncation strategy.

The corrected prompt-fitting experiment contained 50 examples, with 10 examples per dataset across five datasets: GovReport, HotpotQA, MultiFieldQA-en, NarrativeQA, and QASPER.

### 4.2 Token-efficiency results

| Method               | Mean input tokens | Mean output tokens | Mean total tokens | Mean pipeline time (s) |
| -------------------- | ----------------: | -----------------: | ----------------: | ---------------------: |
| Full context         |           2847.90 |              59.34 |           2907.24 |                  13.33 |
| Generic compression  |           2688.30 |              55.88 |           2744.18 |                  12.55 |
| Task-aware oracle    |           2668.08 |              53.54 |           2721.62 |                  12.39 |
| Task-aware predicted |           2679.26 |              51.86 |           2731.12 |                  12.00 |
| Truncation           |           2662.68 |              54.76 |           2717.44 |                   4.71 |

Compared with full context, the methods reduced mean total token consumption by approximately:

- Generic compression: 5.61%.
- Task-aware oracle compression: 6.38%.
- Task-aware predicted compression: 6.06%.
- Truncation: 6.53%.

The task-aware predicted method achieved a lower mean total-token count than full context while also reducing mean pipeline time from approximately 13.33 seconds to 12.00 seconds.

Truncation produced the lowest mean total-token count and the lowest processing time. However, this efficiency advantage must be considered alongside its task-specific quality results.

### 4.3 Task-specific quality observations

The results showed different behaviour across question-answering and summarization tasks.

For question answering, task-aware oracle and predicted compression generally produced higher mean quality than full context in the pilot results. The predicted task-aware method achieved a mean quality of approximately 0.2196, compared with 0.1548 for full context.

For summarization, generic compression achieved a mean ROUGE-L F1 of approximately 0.1556, compared with 0.1340 for full context. The task-aware oracle and predicted methods achieved approximately 0.1404 and 0.1497 respectively.

These results suggest that no single compression strategy performed best across all task families.

### 4.4 Discussion

The experiment demonstrates that context compression can reduce the number of tokens supplied to the LLM without necessarily reducing measured task quality.

However, the task-aware methods did not consistently outperform generic compression. Generic compression performed competitively on summarization, while task-aware compression showed stronger results in the question-answering group.

The results also show that compression efficiency and response quality are separate considerations. Truncation was computationally inexpensive, but its performance should not be assumed equivalent to a method that deliberately selects task-relevant information.

The task-aware predicted method performed competitively with the oracle method in the aggregate pilot measurements. However, the small sample and class imbalance in the classifier prevent a strong conclusion that predicted task awareness reliably matches oracle task awareness.

**Finding:** Task-aware compression demonstrated potential to improve the balance between token consumption and task quality. Its advantage over generic compression was task-dependent rather than universal.

## 5. Experiment 3: Adaptive Response-Token Allocation

### 5.1 Objective

The third experiment investigated whether allocating output-token budgets according to task characteristics could reduce unnecessary generation while maintaining response completeness.

Five allocation strategies were compared:

- O1: Fixed small budget of 32 tokens.
- O2: Fixed medium budget of 128 tokens.
- O3: Fixed large budget of 512 tokens.
- O4: Task-category-based output allocation.
- O5: Adaptive rule-based allocation.

The corrected pilot contained 25 generations across five datasets, with one example per dataset and five allocation strategies per example.

### 5.2 Completion behaviour

The corrected generation records showed:

| Completion status | Count |
| ----------------- | ----: |
| Natural stops     |    15 |
| Length stops      |    10 |
| Total generations |    25 |

A natural stop indicates that generation ended without reaching the configured output limit. A length stop indicates that generation reached the configured token limit.

A length stop is a warning signal, but it does not automatically prove that a response is incomplete. The response content must also be inspected.

### 5.3 Dataset-specific results

**GovReport**

The fixed medium budget achieved a ROUGE-L F1 of 0.3402, compared with 0.2249 for the fixed large budget. The task-category and adaptive methods achieved 0.2391 and 0.2273 respectively.

The fixed small, fixed medium, task-category, and adaptive strategies reached their output limits. The fixed large strategy stopped naturally.

**MultiNews**

The fixed medium strategy achieved a ROUGE-L F1 of 0.1905, while the fixed large, task-category, and adaptive strategies achieved approximately 0.1742.

The fixed small and fixed medium strategies reached their output limits. The larger-budget strategies stopped naturally.

**MultiFieldQA-en**

All five strategies achieved a token F1 of 1.0. The model produced short answers of 16 tokens, and all generations stopped naturally.

This example suggests that a large output budget was unnecessary for this particular question-answering instance.

**QASPER**

The fixed medium strategy achieved the highest token F1 of approximately 0.5694. The fixed large strategy achieved approximately 0.3197, while the task-category and adaptive strategies both achieved approximately 0.2857.

The fixed small, fixed medium, task-category, and adaptive strategies reached their output limits. The fixed large strategy stopped naturally.

**TREC**

All five strategies achieved an Exact Match score of 1.0. The model produced very short classification answers of two tokens, demonstrating that a large output budget was unnecessary for this example.

### 5.4 Discussion

The experiment demonstrates that output requirements vary considerably between tasks.

Short classification and question-answering responses may not require large output budgets. In contrast, summarization tasks can require substantially more tokens to produce complete responses.

The fixed medium budget performed particularly well in the GovReport and QASPER examples. The adaptive strategies did not consistently outperform fixed budgets.

The completion results also demonstrate that an output budget should not be selected using task category alone. The complexity of the input and the expected response length can influence the required output budget.

The experiment is limited by its small sample size. Each dataset contributed only one example, so these results cannot establish a generally optimal output budget.

**Finding:** Adaptive output allocation is a promising approach, but the current pilot does not establish that it consistently improves response quality or completion compared with fixed budgets.

## 6. Experiment 4: Combined System Evaluation

### 6.1 Objective

The fourth experiment evaluated the combined behaviour of context compression and output-token allocation.

Six configurations were compared:

| ID | Context strategy                | Output strategy |
| -- | ------------------------------- | --------------- |
| S1 | Full context                    | Fixed large     |
| S2 | Generic compression             | Fixed large     |
| S3 | Improved task-aware compression | Fixed large     |
| S4 | Full context                    | Adaptive        |
| S5 | Generic compression             | Adaptive        |
| S6 | Improved task-aware compression | Adaptive        |

The experiment contained 54 generations across nine examples from five datasets. Each example was evaluated under all six configurations.

### 6.2 Input-token reduction

The compressed configurations substantially reduced input-token consumption.

For example, on GovReport, mean input tokens decreased from 2,761 with full context to approximately 1,454 with generic compression and 1,453 with improved task-aware compression.

On QASPER, mean input tokens decreased from 2,997 to approximately 1,520 with generic compression and 1,527 with improved task-aware compression.

This represents an input-token reduction of approximately 48% to 50% for these examples.

However, reduced input-token consumption did not guarantee that response quality would remain unchanged.

### 6.3 Dataset-specific quality results

**GovReport**

The full-context fixed configuration achieved a ROUGE-L F1 of 0.2228. Generic compression achieved 0.2321, while improved task-aware compression achieved 0.1212.

The full-context adaptive configuration achieved 0.2537, the highest score in this dataset's pilot comparison. The improved task-aware adaptive configuration achieved 0.1298.

The result indicates that improved task-aware compression did not preserve summarization quality effectively in this example.

**MultiNews**

The full-context fixed configuration achieved a ROUGE-L F1 of approximately 0.1635.

Generic compression achieved approximately 0.1491, while improved task-aware compression achieved approximately 0.1489.

The adaptive configurations produced similar scores, ranging from approximately 0.1530 to 0.1618.

The differences were relatively small, but the sample contained only two examples.

**MultiFieldQA-en**

All six configurations achieved a token F1 of 0.75 and an Exact Match score of 0.5.

The compressed configurations reduced mean input tokens from 2,500.5 to approximately 1,239 to 1,299.5.

In these two examples, compression substantially reduced input-token consumption without changing the measured quality.

**QASPER**

The full-context fixed configuration achieved the highest token F1 of approximately 0.3963.

Generic compression achieved approximately 0.2971, and improved task-aware compression achieved approximately 0.2699.

The adaptive configurations achieved approximately 0.2955, 0.2955, and 0.2835 respectively.

All six adaptive generations reached their output limits. The adaptive output allocation was therefore unable to provide sufficient response capacity for these examples.

**TREC**

The full-context fixed and adaptive configurations both achieved accuracy and Macro-F1 of 1.0.

The generic and improved task-aware compressed configurations achieved accuracy of 0.5 and Macro-F1 of approximately 0.3333.

This indicates that compression removed or weakened information required for correct classification in at least one of the two examples.

### 6.4 Intent-classification error propagation

An important finding emerged from examining the predicted intents used by the combined system.

| Dataset         | Expected task family | Predicted intent   |
| --------------- | -------------------- | ------------------ |
| GovReport       | Summarization        | Other/unknown      |
| MultiNews       | Summarization        | Other/unknown      |
| MultiFieldQA-en | Question answering   | Other/unknown      |
| QASPER          | Question answering   | Classification     |
| TREC            | Classification       | Question answering |

The classifier did not correctly identify the expected task family for any of these five dataset groups.

These errors matter because the predicted intent is used by the task-aware compressor and adaptive allocator. Incorrect task identification can therefore affect both context selection and output-token allocation.

The QASPER results provide a particularly clear example. Its predicted intent was classification, which led to an adaptive output allocation of only 16 tokens. All six adaptive QASPER generations reached the output limit.

This demonstrates a potential error-propagation problem in the proposed architecture.

### 6.5 Discussion

The combined experiment confirms that context compression and adaptive output allocation interact in ways that cannot be inferred from their independent experiments.

Input-token consumption decreased substantially in the compressed configurations. However, quality changes varied by dataset.

Generic compression was competitive on GovReport and MultiNews, while improved task-aware compression performed poorly on GovReport and QASPER. On MultiFieldQA-en, all configurations produced the same measured quality. On TREC, full context outperformed the compressed configurations.

Adaptive allocation also did not consistently improve the results. In QASPER, the incorrect predicted task category resulted in an insufficient output budget.

The combined experiment therefore exposes two important limitations:

1. Task-aware compression depends on accurate task-intent predictions.
2. Adaptive output allocation requires safeguards against incorrect or excessively restrictive budgets.

**Finding:** The combined system successfully demonstrated integration of the four components and substantial input-token reduction. However, the current pilot does not demonstrate consistent improvement in task performance or overall efficiency across datasets.

## 7. Overall Discussion

The four experiments provide evidence about the behaviour of individual components and their integration.

The task-intent classifier achieved high test accuracy, but its Macro-F1 revealed weaknesses in underrepresented categories. This weakness became more apparent in the combined experiment, where the classifier failed to identify the expected task family for the selected dataset groups.

Context compression reduced input-token consumption in both the standalone and combined experiments. However, the effect on response quality differed across datasets. Generic compression sometimes performed as well as or better than task-aware compression.

Adaptive output allocation demonstrated that different tasks have different output-length requirements. Short classification tasks often required very few tokens, while summarization and scientific question-answering tasks required larger budgets. Nevertheless, the adaptive strategy did not consistently outperform fixed output budgets.

The combined experiment showed that component-level improvements do not automatically produce improvements when the components are integrated. Errors in task classification can propagate into compression and output allocation, affecting the final response.

These observations reinforce the importance of evaluating the complete pipeline directly rather than estimating combined performance from the independent experiments.

## 8. Limitations

The findings must be interpreted in light of the following limitations.

### 8.1 Small evaluation samples

The context-compression experiment used 50 examples. The adaptive output-allocation experiment used 25 generations across five examples. The combined experiment used only nine examples across five datasets.

These sample sizes are insufficient for broad generalisation or reliable statistical significance testing.

### 8.2 Incomplete dataset coverage

Although seven LongBench datasets were included in the overall project design, the completed E2 and E4 generation runs did not cover all seven datasets.

HotpotQA and NarrativeQA were not included in the E4 expansion because no eligible examples were available under the applied selection constraints.

### 8.3 Class imbalance

The task-intent classifier was trained on an imbalanced dataset. Rare task categories received limited representation, which affected Macro-F1 and contributed to downstream prediction errors.

### 8.4 Output-budget limitations

Some generations reached their configured output-token limits. This is particularly important in QASPER, where the adaptive configurations produced only 16 output tokens.

### 8.5 Model limitations

The experiments used a relatively small 1.7B-parameter model. Its ability to understand long contexts, follow instructions, and generate detailed answers may be limited compared with larger models.

### 8.6 Limited manual evaluation

Automated metrics provide useful comparisons but cannot fully measure correctness, completeness, relevance, and instruction adherence. A more extensive manually reviewed evaluation would strengthen the conclusions.

### 8.7 Latency and hardware constraints

The experiments were conducted on constrained local hardware. Compression overhead, model inference time, and memory limitations influenced the feasible sample sizes and execution conditions.

## 9. Conclusion

This project investigated whether task-aware context compression and intent-aware response-token allocation could improve LLM task performance per token compared with generic compression and fixed output-token budgets.

The experiments demonstrated that context compression can reduce input-token consumption, with the combined-system pilot showing reductions of approximately 46% to 50% on several datasets. The standalone compression experiment also demonstrated modest reductions in total token consumption.

However, these efficiency improvements did not consistently preserve task quality. Generic compression sometimes outperformed the improved task-aware method, and adaptive output allocation did not consistently outperform fixed budgets.

The classifier achieved 92.02% test accuracy, but its Macro-F1 of 0.6813 exposed weaknesses in minority task categories. The combined experiment further demonstrated that incorrect task predictions can propagate through the system and lead to unsuitable compression and output-budget decisions.

Therefore, the experiments establish the feasibility of implementing and integrating task-aware context compression and adaptive response-token allocation. They also reveal important limitations in classifier reliability, compression quality, and output-budget selection.

**The central research question cannot yet be answered with a definitive claim that the proposed combined system improves task performance per token.** The available results show promising token-efficiency improvements in selected cases, but performance remains task-dependent and the combined evaluation is too small to support general conclusions.

The project provides a working experimental foundation and identifies the improvements required for a more comprehensive evaluation.

## 10. Future Work

The following improvements would strengthen the proposed system:

1. Improve classifier performance on minority task categories through better class balancing and additional representative training examples.
2. Introduce confidence-aware fallback behaviour when the predicted task category is uncertain.
3. Improve the task-aware compression strategy and evaluate its information-retention behaviour across different task families.
4. Introduce minimum output-token safeguards to prevent incorrect task predictions from producing excessively restrictive budgets.
5. Evaluate the system using larger and more representative samples from all seven LongBench datasets.
6. Conduct paired statistical analysis where sample sizes and assumptions permit.
7. Perform manual evaluation of response correctness, completeness, relevance, and instruction adherence.
8. Investigate the trade-off between token consumption, response quality, compression overhead, and end-to-end latency.

## 11. Final Outcome

The project produced:

- A prepared task-intent classification dataset.
- A trained task-intent classification model.
- Multiple context-compression strategies.
- An adaptive response-token allocation component.
- A combined system integrating the classifier, compressor, allocator, and LLM.
- Experiment notebooks and structured generation records.
- Dataset-specific quality and efficiency measurements.
- An analysis of component behaviour, integration issues, and limitations.

The main contribution is an experimental framework for investigating how task intent can guide both input-context compression and response-token allocation. The results demonstrate the potential of this approach while identifying the conditions under which it can fail.

The completed experiments provide a basis for further research into reliable and efficient task-aware LLM processing.
