# Related work: does training-time adversarial training protect against model stealing?

Literature notes for positioning this project (spec.md §1: "adversarial robustness cannot protect
itself"). Every paper below was read from its full text unless marked *(not read)*. Numbers are
quoted from the papers' own tables. Compiled 2026-12-06.

---

## 1. Short answer

**Only one peer-reviewed paper explicitly claims that adversarially training the victim (min-max
over input perturbations) defends against extraction:** Jiang et al., *AMAO*, IEEE TDSC 2024. It
says it is the first to do so. A 2025 arXiv paper (RADEP) repeats the claim with the same design,
and a 2025 survey turns it into a general taxonomy category, but cites the wrong papers for it.

A second, larger group trains the victim at training time with **adversarial / min-max objectives
aimed at the thief**, not at input perturbations: Nasty Teacher, AST, InI, MeCo, GRO, DivQAT. These
are often labelled "adversarial training" or "robust training" but do **not** produce adversarial
robustness. Keep them separate in the paper.

The **counter-evidence** is more direct and better measured. Khaled et al. (PST 2022), BEST
(ICLR 2023), DFHL-RS (AAAI 2024) and the Duddu et al. SoK (S&P 2024) find that adversarially
trained victims are *as or more* extractable and that their robustness transfers to the thief.

| Group | Papers | Claim |
|---|---|---|
| A. AT of the victim protects | AMAO (TDSC'24), RADEP (arXiv'25), Zhao et al. survey (arXiv'25) | AT lowers substitute accuracy / raises queries needed |
| B. Adversarial/min-max training against the thief, not AT | Nasty Teacher (ICLR'21), AST (arXiv'24), InI (MM'23), MeCo (NeurIPS'23), GRO (WSDM'24), DivQAT (arXiv'25); SEAT (AISec'21, detector) | Training-time objective makes outputs less useful to a student |
| C. AT does *not* protect / helps the thief | Khaled et al. (PST'22), BEST (ICLR'23), DFHL-RS (AAAI'24), Duddu et al. SoK (S&P'24); Szyller & Asokan (AAAI'23) on AT × watermarking | AT victims are more extractable; robustness can be stolen |

---

## 2. Group A — papers claiming adversarial training of the victim protects against stealing

### 2.1 AMAO — Jiang, Li, Xu, Zhang, Lu. *A Comprehensive Defense Framework Against Model Extraction Attacks.* IEEE TDSC 21(2):685–700, 2024 (online March 2023). doi:10.1109/TDSC.2023.3261327

- **The claim.** "In the defense framework, for the first time, we introduce the use of
  adversarial training to defend against model extraction attacks." AT is phase 1 of four
  (AT → malicious-query detection → label-flipping adaptive response → ownership verification).
- **Stated mechanism (§IV-B).** Samples near the decision boundary are the most informative for
  the thief, as in active learning. Synthesis attacks (JBDA, JBDA-TR, CloudLeak, ActiveThief)
  manufacture such samples with adversarial perturbations. AT pushes the boundary away, so a
  perturbed query x₀+r₀ often lands on the same side as x₀. The thief then needs more queries,
  which makes the detector's job easier.
- **Evidence.** Std-trained vs AT-trained victims under JBDA-TR, KnockoffNet and CloudLeak on
  MNIST, F-MNIST, CIFAR-10 and ImageNette. The paper says the substitute trained on the AT victim
  "is always lower" in accuracy, and that the effect is larger with hard labels than soft labels.
  *(The table values did not come through in the PDF extraction; check Table III before quoting
  numbers.)*
- **What it does not test.**
  - Only the substitute's **clean** accuracy is measured. It never asks whether the substitute
    inherits **robustness**, which is the asset that cost the defender extra compute.
  - Footnote 10 rules out an AT-aware attacker: "Prior knowledge of the adversarial training phase
    is not helpful for model stealing attacks aimed at model functionality stealing. Thus, we only
    consider the adaptive adversary who is aware of the other three defensive phases."
  - §VI limits the scope to a *data-limited* adversary. The defense is "less effective" when the
    attacker holds unlabeled in-distribution data.
- **Why it matters here.** This is the explicit, peer-reviewed claim this project contradicts.
  Cite it as the foil.

### 2.2 RADEP — Chakraborty, Ahamed, Roy, Banerjee, Choi, Rahman, Hu, Bowen, Shetty. *RADEP: A Resilient Adaptive Defense Framework Against Model Extraction Attacks.* arXiv:2505.19364, 2025

- **The claim.** "RADEP employs progressive adversarial training to enhance model resilience
  against extraction attempts." AT here means FGSM + PGD + DeepFool examples with periodic
  re-injection. It reuses AMAO's four-phase structure, datasets, attacks and baselines.
- **Evidence (Table I, JBDA-TR only, substitute test accuracy, Std. train → Adv. train):**

  | | MNIST | F-MNIST | CIFAR-10 | ImageNette |
  |---|---|---|---|---|
  | hard label | 91.23 → 88.93 | 79.33 → 77.87 | 42.80 → 42.05 | 51.27 → 47.22 |
  | soft label | 95.58 → 91.89 | 81.44 → **82.51** | 43.97 → 43.14 | 55.76 → 54.86 |

  Drops are at most 4 points, and one cell goes the other way. There are no error bars, no ε, and
  no robust accuracy for either victim or substitute. The text claims KnockoffNet and CloudLeak
  were also evaluated, but Table I shows only JBDA-TR.
- **Status.** arXiv only. Weak evidence; cite as propagation of AMAO's claim, not as independent
  support.

### 2.3 Zhao, Li, Ding, Gong, Zhao, Dong. *A Systematic Survey of Model Extraction Attacks and Defenses.* arXiv:2508.15031, 2025

- The taxonomy (Fig. 3) has an **"Adversarial Training"** category under Attack Prevention, written
  as min_θ E[max_δ L(f_θ(x+δ), y)]. §5.3.4 says these techniques "offer a proactive defense …
  particularly effective against query-based attacks."
- **The cited papers do not support that formula.** None of them adversarially trains the victim
  for robustness:
  - **AST** (Yilmaz & Keles) trains the teacher toward sparse logits of adversarial examples.
    That is a deception objective (see §3).
  - **SEAT** (Zhang, Chen, Wagner, AISec 2021) adversarially trains a *query-similarity encoder
    for detection*, not the victim *(not read; per the survey's own description)*.
  - **DAS-AST** (Chen et al., Inscrypt 2020) is an adaptive-softmax *output-perturbation* defense
    *(not read; per DBLP and Oliynyk et al.'s survey)*.
- AMAO is filed under "Holistic Methods", not under "Adversarial Training".
- **Use.** This is the "conventional wisdom" a reviewer may hold. Quote it, then show that the
  category rests on papers that do not perform robustness AT.

---

## 3. Group B — training-time adversarial / min-max objectives against the thief (not robustness AT)

These are training-time defenses, so reviewers may lump them together with Group A. None of them
claims or measures ℓ∞ robustness.

| Paper | Training objective | Threat model | Reported effect |
|---|---|---|---|
| **Nasty Teacher** — Ma, Chen, Hu, You, Xie, Wang. *Undistillable.* ICLR 2021 | min CE − ω·KL(teacher ‖ fixed normal net). The authors call the KL term "adversarial training/learning" | KD-based stealing, incl. data-free KD | CIFAR-10 students −1.7 to −4.3 pts. CIFAR-100 MobileNetV2 student 3.45% (−65.7). Teacher ≤ −1.6 |
| **AST** — Yilmaz & Keles. *Adversarial Sparse Teacher.* arXiv:2403.05181, 2024 | Match clean logits to *sparse logits of PGD examples* (ε = 0.3, 40 steps) from a base model, with a new EPD divergence | KD with access to training data | CIFAR-10 students −1.4 to −6.8. CIFAR-100 ResNet-18 student 44.0 vs 79.1 (−33.0) |
| **InI** — Guo, Liu, Zheng, Liang, Xiao, Wu, Liu. *Isolation and Induction: Training **Robust** DNNs against Model Stealing.* ACM MM 2023 | Gradient isolation (cosine between thief and true gradients) + induction on OOD data. "Robust" means stealing-robust | Knockoff, JBDA, soft label | Up to 48% lower steal accuracy. **App. C:** explicit min-max AT against a surrogate thief is "almost unusable": steal acc. 77.23 vs 79.55 vanilla, or utility collapses to 64.95 |
| **MeCo** — Wang, Shen, Liu, Duan, Zhu, Zhan, Doermann, Gao. NeurIPS 2023 | Distributionally robust (DRO) defensive training of victim + input-randomizing generator | Data-free ME (DFME, MAZE, DFMS-HL) | DFME CIFAR-10 clone 87.36 → 51.68; victim 94.91 → 94.17 |
| **GRO** — Zhang, Yin, Chen, Long. WSDM 2024 | Minimize target loss while maximizing a simulated surrogate's loss (swap matrices) | Recommender systems | *(abstract only)* first ME defense for recommenders |
| **DivQAT** — Khaled, Gohring de Magalhães, Nicolescu. arXiv:2512.23948, 2025 | QAT with −α·KL(quantized ‖ full-precision). Cites AT as the "robust by design" analogy but is not AT | Soft-label Knockoff, DFME, MAZE | e.g. SVHN adversary error +11.75 at victim error +3.50. States it is ineffective against hard-label attacks |

**Terminology hazard.** "Adversarial training" (Nasty Teacher, survey) and "robust" (InI) are used
for objectives unrelated to ℓ∞ robustness. Define AT narrowly in the paper: Madry/TRADES min-max
over input perturbations.

---

## 4. Group C — counter-evidence: AT does not protect, and robustness can be stolen

### 4.1 Khaled, Nicolescu, Gohring de Magalhães. *Careful What You Wish For: on the Extraction of Adversarially Trained Models.* PST 2022. arXiv:2207.10561

- AT victims are **more** extractable. With KnockoffNets (soft labels, ImageNet / F-MNIST query
  pools), substitutes reach "up to ×1.2 higher accuracy and agreement with a fraction lower than
  ×0.75 of the queries". Example, SVHN at B = 15k: natural 57.17% vs PGD-AT (ε = 0.10) 65.39%.
- The substitutes of AT victims are themselves more robust: "the adversarial robustness capability
  is transferable through extraction attacks".
- They state theirs is the first evaluation of extracting AT models. No earlier pro-AT claim is
  cited.
- **Caveats.**
  - The AT is weak: the training set is augmented once with pre-generated FGSM/PGD examples
    (ε ∈ [0.03, 0.15]), not Madry-style on-the-fly AT.
  - Victims are ImageNet-fine-tuned ResNet-34; the surrogate is VGG-16.
  - Robustness is checked with FGSM/PGD only (no AutoAttack).
  - This leaves room for the stronger, RobustBench-grade test this project runs.

### 4.2 BEST — Li, Xu, Guo, Qiu, Li, Zhang. *Extracting Robust Models with Uncertain Examples.* ICLR 2023

- *Boundary Entropy Searching Thief*: queries with high-entropy "uncertain examples" near class
  junctions to extract accuracy *and* robustness with a proxy dataset.
- In DFHL-RS's re-run (Table 3), against a CIFAR-10 ResNet-18 PGD-AT victim (82.57 clean /
  47.91 AA), BEST obtains 67.31 clean / 28.33 AA, so τ ≈ 0.59.

### 4.3 DFHL-RS — Yuan, Chen, Huang, Zhang, Zhang, Yu. *Data-Free Hard-Label Robustness Stealing Attack.* AAAI 2024. arXiv:2312.05924

- **Clone vs victim, same CIFAR-10 setup** (hard labels, no natural data):

  | | clean | AutoAttack |
  |---|---|---|
  | Clone | 77.86 | 39.51 |
  | Victim | 82.57 | 47.91 |

  So τ ≈ 0.82. Results are similar for TRADES and STAT-AWP victims and for WRN-34-10 victims.
- **Same motivation as this project.** "improving model robustness often necessitates the use of
  expensive techniques such as adversarial training, thereby further making stealing robustness a
  more lucrative prospect." This is the qualitative version of our leverage argument. Cite it
  prominently. Our contribution is the *calibrated* cost model, not the observation.
- **Query budget.** E × B × N_C = 300 × 256 × 500 ≈ 38.4M queries. Their Fig. 3 shows the effect
  of fewer queries. Relevant to our 5k–200k budgets.
- Also shows that "Data-Free AT" on the clone (the attacker paying for AT) is poor (11.43 AA).
  This supports our design choice of a standard-trained student.

### 4.4 Duddu, Szyller, Asokan. *SoK: Unintended Interactions among Machine Learning Defenses and Risks.* IEEE S&P 2024. arXiv:2312.04542

- Lists adversarial training → **"Unauthorized model ownership" risk increases**, citing Khaled et
  al.: "model theft of f_rob is easier than f".
- Their conjectured mechanism: robust models give uniform predictions on neighbouring inputs, so a
  derived model needs fewer queries.
- One exception: AT can *reduce* false ownership claims by a malicious accuser.
- They also note their framework has too few factors to predict the AT → ownership interaction
  confidently. This project would supply the missing evidence.

### 4.5 Szyller & Asokan. *Conflicting Interactions Among Protection Mechanisms for ML Models.* AAAI 2023, 37(12):15179–15187. arXiv:2207.01991

- AT **conflicts with backdoor watermarking**. Watermark accuracy stays at 0.97, but the victim's
  adversarial accuracy drops: CIFAR-10 ResNet-20, γ = 10/255, 0.82 → 0.65.
- AT **destroys radioactive-data** verification. Dataset inference is unaffected.
- **Direct relevance to E4** (spec.md §11.3: TRADES + 1% trigger backdoor). Expect the watermark
  to cost victim robustness. Report the watermarked victim's AA next to an un-watermarked TRADES
  control, or the post-training-protection argument will look confounded.

---

## 5. Why the two camps disagree

1. **Different attacks.** AMAO's mechanism is specific to *synthesis* attacks that create queries
   by adversarially perturbing seeds (JBDA-TR, CloudLeak). Khaled, BEST and DFHL-RS use natural
   proxy data or generated data, with entropy-seeking or plain queries. Larger margins on the
   training data do little against those.
2. **Different success metric.** Group A measures only the substitute's *clean* accuracy.
   Group C measures *robust* accuracy, which is what the defender paid for. No Group A paper checks
   whether robustness leaks.
3. **AT strength is unreported.** AMAO and RADEP give no ε and no victim robust accuracy. Khaled et
   al.'s AT is weak. Nobody in Group A uses RobustBench-grade victims.
4. **Adaptive attackers.** AMAO explicitly assumes knowledge of AT is useless to the thief.
   BEST and DFHL-RS are exactly AT-aware thieves.
5. **Budgets differ by up to 3 orders of magnitude.** AMAO/RADEP use 10k–100k queries; DFHL-RS
   uses ~38M.

---

## 6. Implications for this paper

- **Name the foil.** "Jiang et al. (TDSC 2024) propose adversarial training as the first line of
  defense against extraction, and a 2025 survey lists it as a prevention category; we show …".
- **Make the axis the one Group A never measures:** robustness obtained by the thief per attacker
  FLOP, against the defender's FLOPs to produce it.
- **Test AMAO's claim on its own terms.** The `jbda` attack plus the `top1` defense (= hard labels)
  already exist here. Running them on `Standard` vs robust victims reproduces AMAO's setting with
  stronger victims.
- **Cite DFHL-RS alongside Khaled and BEST** as prior evidence that robustness transfers.
  DFHL-RS already makes the "AT is expensive, so robustness stealing is lucrative" argument, but
  without a cost model.
- **Fix two misattributions in the repo.** Both appear at `spec.md:645` and `README.md:11`; the
  second also at `src/extract.py:220`.
  - "Khaled & Cheriet" → **Khaled, Nicolescu & Gohring de Magalhães** (PST 2022).
  - "Yue et al. (ICLR 2023, BEST)" → **Li, Xu, Guo, Qiu, Li & Zhang** (ICLR 2023).
- **E4 watermark:** see §4.5.

## 7. Caveat on the current results in `results/`

The measured τ cannot yet be compared with the papers above.

**Measured students, `results/results.jsonl`, undefended victims, `cifar100` pool unless noted:**

| attack, budget | student clean acc. | fidelity |
|---|---|---|
| `random`, 200k | 0.48 | 0.50 |
| `best`, 200k | 0.32 | 0.33 |
| `best`, 50k | 0.15 | 0.16 |
| `noise`, 50k | 0.101 (AA 0.098, chance level) | — |
| `best`, 50k, `cifar10_train` pool | 0.22 | — |

The `cifar10_train` pool is spec.md's upper bound.

Against the **non-robust `Standard` victim** (94.8% clean), students reach only **7–22% clean
accuracy** (fidelity ≈ chance) at 5k–50k queries.

**Published reference points for the same kind of setup** (KnockoffNets, CIFAR-100 queries →
CIFAR-10 victim, 50k queries):

| Source | Substitute clean acc. |
|---|---|
| RADEP Table III | 69.37 (hard) / 73.02 (soft) |
| DivQAT Table V (QAT victim) | ≈ 79.6 (adversary error 20.40) |

The students are therefore collapsed, not merely under-trained. The cause is likely in the
extraction/training pipeline (spec.md pitfall 1, double normalisation, is the first suspect).

Until this is fixed, τ ≈ 0.1–0.2 would read as *support* for AMAO's claim that robust victims are
hard to steal. That is the opposite of the paper's thesis, and it comes from an artifact.

---

## References (as verified above)

- Chakraborty, A., Ahamed, S. F., Roy, S., Banerjee, S., Choi, K., Rahman, A., Hu, A., Bowen, E., Shetty, S. (2025). RADEP: A Resilient Adaptive Defense Framework Against Model Extraction Attacks. arXiv:2505.19364.
- Chen, J., Wu, C., Shen, S., Zhang, X., Chen, J. (2020). DAS-AST: Defending Against Model Stealing Attacks Based on Adaptive Softmax Transformation. Inscrypt 2020, 21–36. *(not read)*
- Duddu, V., Szyller, S., Asokan, N. (2024). SoK: Unintended Interactions among Machine Learning Defenses and Risks. IEEE S&P 2024. arXiv:2312.04542.
- Guo, J., Liu, A., Zheng, X., Liang, S., Xiao, Y., Wu, Y., Liu, X. (2023). Isolation and Induction: Training Robust Deep Neural Networks against Model Stealing Attacks. ACM MM 2023. doi:10.1145/3581783.3612092. arXiv:2308.00958.
- Jiang, W., Li, H., Xu, G., Zhang, T., Lu, R. (2024). A Comprehensive Defense Framework Against Model Extraction Attacks. IEEE TDSC 21(2):685–700. doi:10.1109/TDSC.2023.3261327.
- Khaled, K., Nicolescu, G., Gohring de Magalhães, F. (2022). Careful What You Wish For: on the Extraction of Adversarially Trained Models. PST 2022. arXiv:2207.10561.
- Khaled, K., Gohring de Magalhães, F., Nicolescu, G. (2025). DivQAT: Enhancing Robustness of Quantized Convolutional Neural Networks against Model Extraction Attacks. arXiv:2512.23948.
- Li, G., Xu, G., Guo, S., Qiu, H., Li, J., Zhang, T. (2023). Extracting Robust Models with Uncertain Examples. ICLR 2023.
- Ma, H., Chen, T., Hu, T.-K., You, C., Xie, X., Wang, Z. (2021). Undistillable: Making A Nasty Teacher That CANNOT Teach Students. ICLR 2021. arXiv:2105.07381.
- Szyller, S., Asokan, N. (2023). Conflicting Interactions Among Protection Mechanisms for Machine Learning Models. AAAI 2023, 37(12):15179–15187. arXiv:2207.01991.
- Wang, Z., Shen, L., Liu, T., Duan, T., Zhu, Y., Zhan, D., Doermann, D., Gao, M. (2023). Defending against Data-Free Model Extraction by Distributionally Robust Defensive Training. NeurIPS 2023.
- Yilmaz, E., Keles, H. Y. (2024). Adversarial Sparse Teacher: Defense Against Distillation-Based Model Stealing Attacks Using Adversarial Examples. arXiv:2403.05181.
- Yuan, X., Chen, K., Huang, W., Zhang, J., Zhang, W., Yu, N. (2024). Data-Free Hard-Label Robustness Stealing Attack. AAAI 2024. arXiv:2312.05924.
- Zhang, S., Yin, H., Chen, H., Long, C. (2024). Defense Against Model Extraction Attacks on Recommender Systems. WSDM 2024. arXiv:2310.16335. *(abstract only)*
- Zhang, Z., Chen, Y., Wagner, D. (2021). SEAT: Similarity Encoder by Adversarial Training for Detecting Model Extraction Attack Queries. AISec 2021. *(not read)*
- Zhao, K., Li, L., Ding, K., Gong, N. Z., Zhao, Y., Dong, Y. (2025). A Systematic Survey of Model Extraction Attacks and Defenses: State-of-the-Art and Perspectives. arXiv:2508.15031.
