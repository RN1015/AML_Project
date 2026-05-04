# Adaptive Model Expansion in Heterogeneous Federated Learning

## Abstract
This project studies adaptive model expansion in heterogeneous federated learning using Fashion-MNIST. Three settings were compared: homogeneous FedAvg with all clients using `LargeMLP`, heterogeneous local training without any cross-model aggregation, and heterogeneous federated learning with a nested-submodel expansion rule inspired more by HeteroFL than by a canonical FLAME method, where `SmallMLP` and `MediumMLP` client weights were expanded into a `LargeMLP` space before aggregation. The motivation for this technique is to let resource-limited clients train smaller subnetworks while still contributing to a single global model through shared overlapping parameters. Model interpretability was analyzed with Integrated Gradients, and attribution similarity was measured using cosine similarity, Spearman rank correlation, and top-k overlap. In the initial small-scale experiment with 5 clients, 5 federated rounds, and 1 local epoch per round, homogeneous FedAvg achieved the best predictive performance, reaching 59.36% accuracy and 0.536 F1-score by round 5. The heterogeneous no-expansion baseline remained weak and unstable, while the expansion method underperformed homogeneous FedAvg and degraded across rounds. Attribution comparisons showed low similarity between homogeneous and expansion-based global explanations, but moderate consistency between pre-expansion and post-expansion explanations within the expansion pipeline.

## Introduction
Federated learning enables multiple clients to train models collaboratively without centralizing raw data. A standard assumption in many federated learning systems is model homogeneity: every client uses the same architecture. In practice, however, clients may have very different compute, memory, and latency constraints. Lightweight clients may only support small models, while stronger clients can train larger models. This creates a heterogeneous learning environment in which direct weight aggregation becomes nontrivial.

A key challenge is how to coordinate learning across different model sizes without discarding the practical benefits of heterogeneous deployment. One possible approach is model expansion, where smaller client models are embedded into a larger shared parameter space before aggregation. This idea appears most clearly in HeteroFL, where clients train nested subnetworks of a larger global model so that overlapping parameters can still be shared across devices with different capabilities. This project investigates whether a simplified expansion strategy of that kind can improve collaboration between heterogeneous clients, and whether the resulting global model preserves meaningful explanations in addition to predictive accuracy.

## Problem Statement
The core problem is to support federated learning when clients do not share the same model architecture. In this project, clients use one of three multilayer perceptrons: `SmallMLP`, `MediumMLP`, or `LargeMLP`. Because their parameter shapes differ, standard FedAvg cannot directly aggregate their weights. If no mechanism is introduced, heterogeneous clients can only train locally, which loses the benefit of federation.

This project evaluates whether a simple expansion-based approach can bridge that gap. Specifically, weights from smaller models are mapped into the top-left submatrices of a large model, with missing weights zero-initialized, so that all client updates become compatible with `LargeMLP`. The study asks whether this improves learning and whether it preserves attribution behavior under Integrated Gradients.

## Research Questions
1. How does homogeneous FedAvg compare to heterogeneous training settings on Fashion-MNIST in terms of accuracy, F1-score, and convergence loss?
2. Does heterogeneous training without expansion provide meaningful learning progress when different clients train different model sizes independently?
3. Can HeteroFL-inspired expansion support heterogeneous federated aggregation effectively in this simplified setting?
4. How similar are the learned explanations from homogeneous FedAvg and the expansion-based heterogeneous method?
5. How much attribution information is preserved when a small or medium client model is expanded into large-model parameter space?

## Methodology
Three methods were implemented.

`Homogeneous FedAvg`:  
All clients use `LargeMLP`. At each round, the current global model is sent to every client, each client trains locally, and client weights are aggregated with weighted FedAvg using the number of local training samples.

`Heterogeneous Local Training Without Expansion`:  
Clients use mixed model sizes and train only their own models locally. No aggregation is performed across architectures. After each round, the average client loss, accuracy, and F1-score are computed over the participating clients.

`Heterogeneous FL with HeteroFL-Inspired Expansion`:  
Clients use mixed model sizes. Small and medium client weights are expanded into the `LargeMLP` parameter space by copying weights into the matching top-left portion of the larger tensors and filling missing parameters with zeros. The expanded models are then aggregated with weighted FedAvg. Before the next round, the global large model is mapped back to each client by loading the matching parameter subset.

The reason for using this kind of technique in the literature is practical. Methods such as HeteroFL aim to let weaker devices train smaller nested subnetworks, thereby reducing local computation and communication, while still allowing all clients to contribute to one shared global model through the overlapping parameter region. In the original motivation, the top-left or nested subnetwork structure is a simple way to keep the parameter correspondence consistent across model sizes.

For interpretability, Integrated Gradients with a zero baseline was used to compute feature attributions on Fashion-MNIST inputs. Attribution comparisons were measured with:

- cosine similarity
- Spearman rank correlation
- top-k overlap with `k = 50`

Two attribution comparisons were studied:

- `homogeneous_vs_flame`: comparison between the round-wise global attributions from homogeneous FedAvg and FLAME expansion
- `pre_vs_post_expansion`: comparison between client attributions before expansion and the corresponding expanded large-model attributions

## Experimental Setup
Dataset:
- Fashion-MNIST

Models:
- `SmallMLP`: `784 -> 64 -> 10`
- `MediumMLP`: `784 -> 128 -> 64 -> 10`
- `LargeMLP`: `784 -> 256 -> 128 -> 10`

Client allocation for heterogeneous settings:
- 40% `SmallMLP`
- 30% `MediumMLP`
- 30% `LargeMLP`

Initial experiment configuration:
- clients = 5
- rounds = 5
- local_epochs = 1
- batch_size = 64
- optimizer = Adam
- loss = cross-entropy

The small-scale setup was chosen intentionally before moving to a larger planned setting of 10 clients and 20 rounds.

## Results
Final round training results from the 5-client, 5-round experiment were:

- `Homogeneous FedAvg`: accuracy = 0.5936, F1-score = 0.5356, loss = 1.1978
- `Heterogeneous No Expansion`: accuracy = 0.2318, F1-score = 0.1026, loss = 21.3119
- `FLAME Expansion`: accuracy = 0.1819, F1-score = 0.0902, loss = 2.2594

Round-wise behavior:

`Homogeneous FedAvg`
- Accuracy improved from 0.4242 to 0.5936
- F1-score improved from 0.3330 to 0.5356
- Loss decreased from 1.6681 to 1.1978

`Heterogeneous No Expansion`
- Accuracy stayed nearly flat around 0.228 to 0.232
- F1-score stayed near 0.10
- Loss increased sharply from 9.4985 to 21.3119

`FLAME Expansion`
- Accuracy dropped from 0.2442 to 0.1819
- F1-score dropped from 0.1299 to 0.0902
- Loss stayed high, around 2.25 to 2.27

### Training Plots
![Accuracy vs Federated Round](figures/accuracy_vs_round.png)

![F1-score vs Federated Round](figures/f1_score_vs_round.png)

![Loss vs Federated Round](figures/loss_vs_round.png)

Attribution similarity:

`Homogeneous vs FLAME`
- Round 1: cosine = -0.1551, Spearman = 0.0420, top-k overlap = 0.08
- Round 5: cosine = 0.1518, Spearman = 0.1664, top-k overlap = 0.16

These values are generally low, indicating that the explanations learned by the expansion-based method differ substantially from those learned by homogeneous FedAvg.

`Pre-Expansion vs Post-Expansion`
- Cosine similarity remained about 0.3333 across all rounds
- Spearman correlation remained about 0.3333 across all rounds
- Top-k overlap ranged from 0.3533 to 0.4133

These values suggest that expansion preserves some attribution structure, but only partially.

### Attribution Plots
![Attribution Cosine Similarity Comparison](figures/attribution_cosine_similarity.png)

![Spearman Correlation Comparison](figures/spearman_correlation_comparison.png)

![Top-k Attribution Overlap Comparison](figures/top_k_overlap_comparison.png)

## Discussion
The strongest result is that homogeneous FedAvg clearly outperformed both heterogeneous alternatives in this small experiment. Its accuracy, F1-score, and loss all improved steadily, which indicates stable convergence under standard aggregation when all clients share the same architecture.

The heterogeneous no-expansion baseline performed poorly, which is not surprising. Without a mechanism for knowledge transfer across different architectures, each client effectively learns alone on a limited non-IID partition. Averaging performance across these isolated learners produces weak overall results, and the rising loss suggests unstable training or poor generalization under this setup.

The expansion-based method is more interesting. It introduced a shared aggregation space and therefore restored a federated update path, but performance was still poor and even degraded across rounds. The reason this type of technique is used in prior work is that it offers a simple, implementation-friendly way to let heterogeneous clients share a single global model: smaller clients train a consistent nested subset of the larger model, so overlapping parameters can still benefit from federation. In principle, this should preserve a common parameter correspondence while reducing client cost.

However, this implementation differs from the stronger version of that idea in several ways, which likely explains the failure here. First, missing parameters from small and medium clients are zero-initialized before full FedAvg aggregation. That means parts of the large model that do not exist on smaller clients are effectively averaged with zeros, which systematically drags those parameters toward zero instead of averaging only across the clients that actually trained them. Second, the three local models are not strictly nested versions of the same architecture class: `SmallMLP` has no `fc2` layer, whereas `MediumMLP` and `LargeMLP` do. This weakens the semantic meaning of a simple top-left parameter copy, because corresponding coordinates do not necessarily represent comparable features across models. Third, the experiment is very small, with only 5 clients, 5 rounds, and 1 local epoch, so any instability caused by architectural mismatch or poor aggregation is less likely to be corrected over time. Under these conditions, the expansion rule makes aggregation possible, but it does not create a sufficiently well-aligned shared representation space.

The attribution results support this interpretation. The low `homogeneous_vs_flame` similarity indicates that the expansion-based method is not learning explanations close to the homogeneous reference model. At the same time, the moderate `pre_vs_post_expansion` similarity shows that expansion is not random; some local explanatory structure survives the transformation. In other words, the problem is not that expansion destroys all information, but that the preserved information may still be insufficient for stable and effective federated aggregation once zero-padded and averaged across mismatched model structures.

## Limitations
This study has several limitations.

- The reported experiment is intentionally small: 5 clients, 5 rounds, and 1 local epoch.
- Only MLPs were used; convolutional models may behave differently on Fashion-MNIST.
- The expansion rule was deliberately simple and is better described as a HeteroFL-inspired baseline than as a canonical FLAME method.
- Zero-padding missing parameters before FedAvg is a particularly strong simplification and likely introduces bias into the global update.
- Attribution was computed on a limited reference setting rather than a large evaluation pool.
- The heterogeneous no-expansion baseline is not a true federated method, so it mainly serves as a control condition.
- Larger experiments with 10 clients and 20 rounds were planned but not yet analyzed in this report.

## Conclusion
This project examined adaptive model expansion for heterogeneous federated learning on Fashion-MNIST. In the initial experiment, homogeneous FedAvg was the best-performing method by a wide margin, achieving 59.36% accuracy and 0.536 F1-score after 5 rounds. Heterogeneous local training without expansion showed little useful progress, and the HeteroFL-inspired expansion baseline enabled aggregation but did not yet produce competitive performance.

Interpretability analysis showed that the expansion method preserved some attribution structure from local models after expansion, but its global explanations remained quite different from those of homogeneous FedAvg. Overall, the results suggest that the motivation behind nested-submodel aggregation is sound, because it offers a way for heterogeneous devices to share overlapping parameters in one federated system, but this specific implementation is too naive. Stronger masked aggregation, strictly nested architectures, better initialization of missing neurons, or distillation-based transfer may be necessary to make adaptive model expansion practically effective in heterogeneous federated learning.
